// infer_yolo.cpp
// Loads a YOLO11n TRT engine, runs inference with synthetic input, and
// benchmarks GPU inference and C++ post-processing (D2H + NMS) SEPARATELY.
//
// Usage (from project root):
//   ./build/trt_yolo_infer [engine] [batch] [warmup] [bench_iters]
// Defaults: models/yolo11n_fp32.engine  1  10  200

#include "trt_utils.h"
#include "yolo_postprocess.h"

#include <NvInfer.h>
#include <NvInferVersion.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// ── CUDA error check ──────────────────────────────────────────────────────────
#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess)                                                  \
            throw std::runtime_error(                                           \
                std::string("CUDA error at " __FILE__ ":") +                   \
                std::to_string(__LINE__) + " — " + cudaGetErrorString(_e));     \
    } while (0)

// ── CUDA Event RAII ───────────────────────────────────────────────────────────
struct CudaEvent {
    cudaEvent_t ev{};
    CudaEvent()  { CUDA_CHECK(cudaEventCreate(&ev)); }
    ~CudaEvent() { cudaEventDestroy(ev); }
    void record(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(ev, s)); }
    static float elapsed_ms(const CudaEvent& s, const CudaEvent& e) {
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s.ev, e.ev));
        return ms;
    }
};

// ── Main ──────────────────────────────────────────────────────────────────────
int main(int argc, char* argv[])
{
    const std::string engine_path = (argc > 1) ? argv[1] : "models/yolo11n_fp32.engine";
    const int batch_size = (argc > 2) ? std::stoi(argv[2]) : 1;
    const int n_warmup   = (argc > 3) ? std::stoi(argv[3]) : 10;
    const int n_bench    = (argc > 4) ? std::stoi(argv[4]) : 200;

    std::cout << "╔══════════════════════════════════════════════╗\n";
    std::cout << "║     YOLO11n TRT Inference Benchmark          ║\n";
    std::cout << "╚══════════════════════════════════════════════╝\n";
    std::cout << "TensorRT version : "
              << NV_TENSORRT_MAJOR << '.' << NV_TENSORRT_MINOR << '.' << NV_TENSORRT_PATCH << '\n';
    std::cout << "Engine           : " << engine_path << '\n';
    std::cout << "Batch size       : " << batch_size  << '\n';
    std::cout << "Warm-up / bench  : " << n_warmup << " / " << n_bench << '\n';
    std::cout << "────────────────────────────────────────────────\n\n";

    // ── Load engine ───────────────────────────────────────────────────────────
    Logger logger(nvinfer1::ILogger::Severity::kWARNING);

    std::cout << "[Runtime] Loading engine from disk ...\n";
    const auto engine_data = read_file(engine_path);

    TrtPtr<nvinfer1::IRuntime> runtime{nvinfer1::createInferRuntime(logger)};
    if (!runtime) throw std::runtime_error("createInferRuntime failed");

    TrtPtr<nvinfer1::ICudaEngine> engine{
        runtime->deserializeCudaEngine(engine_data.data(), engine_data.size())
    };
    if (!engine) throw std::runtime_error("deserializeCudaEngine failed");

    TrtPtr<nvinfer1::IExecutionContext> context{engine->createExecutionContext()};
    if (!context) throw std::runtime_error("createExecutionContext failed");

    std::cout << "[Runtime] Engine deserialized. I/O tensors: "
              << engine->getNbIOTensors() << '\n';

    // ── Set input shape (batch dynamic; H=W fixed at 640) ────────────────────
    const nvinfer1::Dims4 input_dims{batch_size, 3, 640, 640};
    if (!context->setInputShape("images", input_dims))
        throw std::runtime_error("setInputShape failed for 'images'");

    // Verify output shape resolved correctly.
    const nvinfer1::Dims out_dims = context->getTensorShape("output0");
    std::cout << "[Shape] input  'images'  : ["
              << batch_size << ", 3, 640, 640]\n";
    std::cout << "[Shape] output 'output0' : [";
    for (int i = 0; i < out_dims.nbDims; ++i)
        std::cout << out_dims.d[i] << (i + 1 < out_dims.nbDims ? ", " : "]\n");

    // ── Allocate GPU buffers ──────────────────────────────────────────────────
    // Input:  [B, 3, 640, 640]  float32 = B × 4.69 MB
    // Output: [B, 84, 8400]     float32 = B × 2.69 MB
    const size_t input_bytes  = static_cast<size_t>(batch_size) * 3 * 640 * 640 * sizeof(float);
    const size_t output_elems = static_cast<size_t>(batch_size) * YOLO_OUTPUT_CH * YOLO_NUM_ANCHORS;
    const size_t output_bytes = output_elems * sizeof(float);

    void* gpu_input  = nullptr;
    void* gpu_output = nullptr;
    CUDA_CHECK(cudaMalloc(&gpu_input,  input_bytes));
    CUDA_CHECK(cudaMalloc(&gpu_output, output_bytes));

    std::cout << "[Buffer] GPU input   : " << input_bytes  / 1024 << " KB\n";
    std::cout << "[Buffer] GPU output  : " << output_bytes / 1024 << " KB\n";

    if (!context->setTensorAddress("images",  gpu_input))
        throw std::runtime_error("setTensorAddress failed for 'images'");
    if (!context->setTensorAddress("output0", gpu_output))
        throw std::runtime_error("setTensorAddress failed for 'output0'");

    // ── Synthetic input ───────────────────────────────────────────────────────
    // Fill with 0.5f — a plausible post-normalisation pixel value.
    // (ImageNet-normalised pixels sit around 0; 0.5 is within the valid range.)
    // Input is uploaded once and reused every benchmark iteration.
    {
        std::vector<float> dummy(input_bytes / sizeof(float), 0.5f);
        CUDA_CHECK(cudaMemcpy(gpu_input, dummy.data(),
                              input_bytes, cudaMemcpyHostToDevice));
    }
    std::cout << "[Input]  Synthetic data: constant 0.5f  ("
              << input_bytes / 1024 << " KB)\n";

    // ── Host output buffer (for D2H copy + NMS) ───────────────────────────────
    std::vector<float> host_output(output_elems);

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

    // ── Benchmark loop ────────────────────────────────────────────────────────
    // GPU time  : CUDA events around enqueueV3 only.
    // CPU time  : chrono around D2H memcpy + NMS (both are CPU-visible work).
    std::cout << "[Bench] Running " << n_bench << " iterations ...\n";

    std::vector<float> gpu_times, cpu_times;
    gpu_times.reserve(n_bench);
    cpu_times.reserve(n_bench);

    CudaEvent ev_start, ev_stop;
    int last_det_count = 0;

    for (int iter = 0; iter < n_bench; ++iter) {

        // ── Pure GPU inference ────────────────────────────────────────────────
        ev_start.record(stream);
        if (!context->enqueueV3(stream))
            throw std::runtime_error("enqueueV3 failed at iter " + std::to_string(iter));
        ev_stop.record(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        gpu_times.push_back(CudaEvent::elapsed_ms(ev_start, ev_stop));

        // ── D2H copy + C++ NMS ────────────────────────────────────────────────
        const auto t0 = std::chrono::high_resolution_clock::now();

        CUDA_CHECK(cudaMemcpy(host_output.data(), gpu_output,
                              output_bytes, cudaMemcpyDeviceToHost));

        last_det_count = 0;
        for (int b = 0; b < batch_size; ++b) {
            const float* batch_ptr = host_output.data() +
                static_cast<std::ptrdiff_t>(b) * YOLO_OUTPUT_CH * YOLO_NUM_ANCHORS;
            auto dets = yolo_postprocess(batch_ptr);
            last_det_count += static_cast<int>(dets.size());
        }

        const auto t1 = std::chrono::high_resolution_clock::now();
        cpu_times.push_back(
            std::chrono::duration<float, std::milli>(t1 - t0).count());
    }

    // ── Statistics ────────────────────────────────────────────────────────────
    auto stats = [](const std::vector<float>& v) {
        const float avg = std::accumulate(v.begin(), v.end(), 0.f) /
                          static_cast<float>(v.size());
        const float mn  = *std::min_element(v.begin(), v.end());
        const float mx  = *std::max_element(v.begin(), v.end());
        std::vector<float> s = v;
        std::sort(s.begin(), s.end());
        const float p99 = s[static_cast<size_t>(v.size() * 0.99f)];
        return std::make_tuple(avg, mn, mx, p99);
    };

    auto [g_avg, g_min, g_max, g_p99] = stats(gpu_times);
    auto [c_avg, c_min, c_max, c_p99] = stats(cpu_times);
    const float total_avg  = g_avg + c_avg;
    const float throughput = static_cast<float>(batch_size) * 1000.f / total_avg;

    // ── Report ────────────────────────────────────────────────────────────────
    auto fmtf = [](float v) -> std::string {
        char buf[32]; std::snprintf(buf, sizeof(buf), "%.3f ms", v); return buf;
    };
    auto row = [](const std::string& lbl, const std::string& val) {
        const int pad_lbl = 16, pad_val = 26;
        std::cout << "║  " << lbl
                  << std::string(pad_lbl - static_cast<int>(lbl.size()), ' ')
                  << ": " << val
                  << std::string(pad_val - static_cast<int>(val.size()), ' ')
                  << "║\n";
    };

    std::cout << "\n╔══════════════════════════════════════════════╗\n";
    std::cout << "║        Benchmark Results — YOLO11n FP32      ║\n";
    std::cout << "╠══════════════════════════════════════════════╣\n";
    row("Batch size",    std::to_string(batch_size));
    row("Iters",         std::to_string(n_bench));
    row("Detections",    std::to_string(last_det_count) + " (last iter)");

    std::cout << "╠══════════════════════════════════════════════╣\n";
    std::cout << "║  [GPU Inference only]                        ║\n";
    row("avg",  fmtf(g_avg));
    row("min",  fmtf(g_min));
    row("max",  fmtf(g_max));
    row("p99",  fmtf(g_p99));

    std::cout << "╠══════════════════════════════════════════════╣\n";
    std::cout << "║  [CPU Post-process: D2H + NMS]               ║\n";
    row("avg",  fmtf(c_avg));
    row("min",  fmtf(c_min));
    row("max",  fmtf(c_max));
    row("p99",  fmtf(c_p99));

    std::cout << "╠══════════════════════════════════════════════╣\n";
    std::cout << "║  [End-to-End]                                ║\n";
    row("total avg",   fmtf(total_avg));
    row("throughput",  std::to_string(static_cast<int>(throughput)) + " img/s");
    std::cout << "╚══════════════════════════════════════════════╝\n";

    // ── Cleanup ───────────────────────────────────────────────────────────────
    CUDA_CHECK(cudaStreamDestroy(stream));
    cudaFree(gpu_input);
    cudaFree(gpu_output);

    return EXIT_SUCCESS;
}
