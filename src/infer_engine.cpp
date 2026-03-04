// infer_engine.cpp
// Loads a serialized TensorRT engine, allocates GPU buffers, and runs a
// micro-benchmark: warm-up N_WARMUP iterations then N_BENCH timed iterations.
// Reports average / min / max latency (ms) and throughput (img/s).
//
// Usage (from project root):
//   ./build/trt_infer [engine_path] [batch_size] [warmup] [bench_iters]
// Defaults: models/resnet18.engine  1  10  200

#include <NvInfer.h>
#include <NvInferVersion.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// ── Macros ────────────────────────────────────────────────────────────────────

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess) {                                               \
            throw std::runtime_error(                                          \
                std::string("CUDA error at " __FILE__ ":") +                  \
                std::to_string(__LINE__) + " — " +                             \
                cudaGetErrorString(_e));                                       \
        }                                                                      \
    } while (0)

// ── TensorRT Logger ───────────────────────────────────────────────────────────

class Logger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        // Suppress verbose TRT info during benchmarking; show warnings+.
        if (severity > Severity::kWARNING)
            return;
        switch (severity) {
        case Severity::kINTERNAL_ERROR: std::cerr << "[TRT INTERNAL_ERROR] "; break;
        case Severity::kERROR:          std::cerr << "[TRT ERROR]          "; break;
        case Severity::kWARNING:        std::cerr << "[TRT WARNING]        "; break;
        default: break;
        }
        std::cerr << msg << '\n';
    }
};

// ── Helpers ───────────────────────────────────────────────────────────────────

template <typename T>
using TrtPtr = std::unique_ptr<T>;

// Read raw bytes from a file into a vector.
static std::vector<char> read_file(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs)
        throw std::runtime_error("Cannot open file: " + path);

    const auto size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);

    std::vector<char> buf(static_cast<size_t>(size));
    if (!ifs.read(buf.data(), size))
        throw std::runtime_error("Read error: " + path);

    return buf;
}

// Total number of elements in a Dims (all dims must be > 0).
static size_t dims_volume(const nvinfer1::Dims& d)
{
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i)
        v *= static_cast<size_t>(d.d[i]);
    return v;
}

// ── CUDA Event RAII wrapper ───────────────────────────────────────────────────

struct CudaEvent {
    cudaEvent_t ev{};
    CudaEvent()  { CUDA_CHECK(cudaEventCreate(&ev)); }
    ~CudaEvent() { cudaEventDestroy(ev); }
    void record(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(ev, s)); }
    static float elapsed_ms(const CudaEvent& start, const CudaEvent& stop) {
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start.ev, stop.ev));
        return ms;
    }
};

// ── Main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[])
{
    const std::string engine_path = (argc > 1) ? argv[1] : "models/resnet18.engine";
    const int         batch_size  = (argc > 2) ? std::stoi(argv[2]) : 1;
    const int         n_warmup    = (argc > 3) ? std::stoi(argv[3]) : 10;
    const int         n_bench     = (argc > 4) ? std::stoi(argv[4]) : 200;

    std::cout << "╔══════════════════════════════════════════════╗\n";
    std::cout << "║      TensorRT Inference Benchmark — Stage 4  ║\n";
    std::cout << "╚══════════════════════════════════════════════╝\n";
    std::cout << "TensorRT version : "
              << NV_TENSORRT_MAJOR << '.'
              << NV_TENSORRT_MINOR << '.'
              << NV_TENSORRT_PATCH << '\n';
    std::cout << "Engine file      : " << engine_path  << '\n';
    std::cout << "Batch size       : " << batch_size   << '\n';
    std::cout << "Warm-up iters    : " << n_warmup     << '\n';
    std::cout << "Benchmark iters  : " << n_bench      << '\n';
    std::cout << "────────────────────────────────────────────────\n\n";

    // ── Load & deserialize engine ─────────────────────────────────────────────
    Logger logger;

    std::cout << "[Runtime] Loading engine from disk ...\n";
    const auto engine_data = read_file(engine_path);

    TrtPtr<nvinfer1::IRuntime> runtime{
        nvinfer1::createInferRuntime(logger)
    };
    if (!runtime)
        throw std::runtime_error("createInferRuntime failed");

    TrtPtr<nvinfer1::ICudaEngine> engine{
        runtime->deserializeCudaEngine(engine_data.data(), engine_data.size())
    };
    if (!engine)
        throw std::runtime_error("deserializeCudaEngine failed");

    std::cout << "[Runtime] Engine deserialized. "
              << "I/O tensors: " << engine->getNbIOTensors() << '\n';

    // ── Execution context ─────────────────────────────────────────────────────
    TrtPtr<nvinfer1::IExecutionContext> context{
        engine->createExecutionContext()
    };
    if (!context)
        throw std::runtime_error("createExecutionContext failed");

    // ── Inspect tensors & allocate GPU buffers ────────────────────────────────
    const int n_tensors = engine->getNbIOTensors();

    struct TensorInfo {
        std::string name;
        nvinfer1::TensorIOMode mode;
        nvinfer1::DataType dtype;
        nvinfer1::Dims dims;
        size_t bytes{};
        void* gpu_ptr{};
    };

    std::vector<TensorInfo> tensors(n_tensors);

    // First pass: set input shapes so we can query output shapes.
    for (int i = 0; i < n_tensors; ++i) {
        auto& t   = tensors[i];
        t.name    = engine->getIOTensorName(i);
        t.mode    = engine->getTensorIOMode(t.name.c_str());
        t.dtype   = engine->getTensorDataType(t.name.c_str());
        t.dims    = engine->getTensorShape(t.name.c_str());

        if (t.mode == nvinfer1::TensorIOMode::kINPUT) {
            // Substitute any dynamic (-1) dimension with the chosen batch size.
            nvinfer1::Dims concrete = t.dims;
            for (int d = 0; d < concrete.nbDims; ++d)
                if (concrete.d[d] < 0)
                    concrete.d[d] = batch_size;

            if (!context->setInputShape(t.name.c_str(), concrete))
                throw std::runtime_error(
                    "setInputShape failed for tensor: " + t.name);
            t.dims = concrete;
        }
    }

    // Second pass: resolve output shapes (now that input shapes are fixed).
    for (int i = 0; i < n_tensors; ++i) {
        auto& t = tensors[i];
        if (t.mode == nvinfer1::TensorIOMode::kOUTPUT)
            t.dims = context->getTensorShape(t.name.c_str());

        // Bytes = elements * sizeof(dtype)
        size_t elem_size = 4; // float32 default
        if (t.dtype == nvinfer1::DataType::kHALF)   elem_size = 2;
        if (t.dtype == nvinfer1::DataType::kINT8)    elem_size = 1;
        if (t.dtype == nvinfer1::DataType::kINT32)   elem_size = 4;
        if (t.dtype == nvinfer1::DataType::kBOOL)    elem_size = 1;

        t.bytes = dims_volume(t.dims) * elem_size;

        CUDA_CHECK(cudaMalloc(&t.gpu_ptr, t.bytes));

        std::cout << "[Buffer] " << (t.mode == nvinfer1::TensorIOMode::kINPUT ? "IN " : "OUT")
                  << "  '" << t.name << "'  shape=[";
        for (int d = 0; d < t.dims.nbDims; ++d)
            std::cout << t.dims.d[d] << (d + 1 < t.dims.nbDims ? "," : "");
        std::cout << "]  " << t.bytes / 1024 << " KB\n";

        // Bind tensor address to context.
        if (!context->setTensorAddress(t.name.c_str(), t.gpu_ptr))
            throw std::runtime_error("setTensorAddress failed for: " + t.name);
    }

    // Fill input with zeros (synthetic data — we're measuring latency, not accuracy).
    for (auto& t : tensors) {
        if (t.mode == nvinfer1::TensorIOMode::kINPUT)
            CUDA_CHECK(cudaMemset(t.gpu_ptr, 0, t.bytes));
    }

    // ── CUDA stream ───────────────────────────────────────────────────────────
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));

    // ── Warm-up ───────────────────────────────────────────────────────────────
    std::cout << "\n[Bench] Warming up (" << n_warmup << " iters) ...\n";
    for (int i = 0; i < n_warmup; ++i) {
        if (!context->enqueueV3(stream))
            throw std::runtime_error("enqueueV3 failed during warm-up");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::cout << "[Bench] Warm-up complete.\n";

    // ── Benchmark ─────────────────────────────────────────────────────────────
    std::cout << "[Bench] Running " << n_bench << " iterations ...\n";

    std::vector<float> latencies;
    latencies.reserve(n_bench);

    CudaEvent ev_start, ev_stop;

    for (int i = 0; i < n_bench; ++i) {
        ev_start.record(stream);
        if (!context->enqueueV3(stream))
            throw std::runtime_error("enqueueV3 failed at iter " + std::to_string(i));
        ev_stop.record(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        latencies.push_back(CudaEvent::elapsed_ms(ev_start, ev_stop));
    }

    // ── Statistics ────────────────────────────────────────────────────────────
    const float avg_ms = std::accumulate(latencies.begin(), latencies.end(), 0.f)
                         / static_cast<float>(n_bench);
    const float min_ms = *std::min_element(latencies.begin(), latencies.end());
    const float max_ms = *std::max_element(latencies.begin(), latencies.end());

    // p99 latency
    std::vector<float> sorted = latencies;
    std::sort(sorted.begin(), sorted.end());
    const float p99_ms = sorted[static_cast<size_t>(n_bench * 0.99f)];

    const float throughput = static_cast<float>(batch_size) * 1000.f / avg_ms;

    std::cout << "\n╔══════════════════════════════════════════════╗\n";
    std::cout << "║              Benchmark Results               ║\n";
    std::cout << "╠══════════════════════════════════════════════╣\n";
    std::cout << "║  Batch size  : " << batch_size
              << std::string(30 - std::to_string(batch_size).size(), ' ') << "║\n";
    std::cout << "║  Iters       : " << n_bench
              << std::string(30 - std::to_string(n_bench).size(), ' ') << "║\n";
    std::cout << "╠══════════════════════════════════════════════╣\n";

    auto fmtf = [](float v, int dec = 3) -> std::string {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.*f ms", dec, v);
        return buf;
    };

    auto print_row = [](const std::string& label, const std::string& val) {
        std::cout << "║  " << label
                  << std::string(14 - label.size(), ' ')
                  << ": " << val
                  << std::string(28 - val.size(), ' ') << "║\n";
    };

    print_row("Latency avg",  fmtf(avg_ms));
    print_row("Latency min",  fmtf(min_ms));
    print_row("Latency max",  fmtf(max_ms));
    print_row("Latency p99",  fmtf(p99_ms));
    print_row("Throughput",   std::to_string(static_cast<int>(throughput)) + " img/s");

    std::cout << "╚══════════════════════════════════════════════╝\n";

    // ── Cleanup ───────────────────────────────────────────────────────────────
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (auto& t : tensors)
        cudaFree(t.gpu_ptr);

    return EXIT_SUCCESS;
}
