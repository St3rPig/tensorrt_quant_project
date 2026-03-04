// build_engine.cpp
// Parses models/resnet18.onnx and compiles it into a TensorRT engine saved
// at models/resnet18.engine.  Run from the project root directory.

#include <NvInfer.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

// ── TensorRT Logger ───────────────────────────────────────────────────────────
class Logger : public nvinfer1::ILogger
{
public:
    // Show INFO and above; suppress verbose chatter.
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity > Severity::kINFO)
            return;

        switch (severity) {
        case Severity::kINTERNAL_ERROR: std::cerr << "[TRT INTERNAL_ERROR] "; break;
        case Severity::kERROR:          std::cerr << "[TRT ERROR]          "; break;
        case Severity::kWARNING:        std::cout << "[TRT WARNING]        "; break;
        case Severity::kINFO:           std::cout << "[TRT INFO]           "; break;
        default:                        std::cout << "[TRT VERBOSE]        "; break;
        }
        (severity <= Severity::kWARNING ? std::cerr : std::cout) << msg << '\n';
    }
};

// ── Helpers ───────────────────────────────────────────────────────────────────

// TRT 10 objects are destroyed with delete (destroy() was removed).
// Wrap them in unique_ptr for automatic cleanup.
template <typename T>
using TrtPtr = std::unique_ptr<T>;

static void save_engine(const nvinfer1::IHostMemory& mem,
                        const std::string& path)
{
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs)
        throw std::runtime_error("Cannot open output file: " + path);

    ofs.write(static_cast<const char*>(mem.data()),
              static_cast<std::streamsize>(mem.size()));

    if (!ofs)
        throw std::runtime_error("Write failed: " + path);
}

// ── Main ──────────────────────────────────────────────────────────────────────
int main(int argc, char* argv[])
{
    const std::string onnx_path   = (argc > 1) ? argv[1] : "models/resnet18.onnx";
    const std::string engine_path = (argc > 2) ? argv[2] : "models/resnet18.engine";

    std::cout << "=== TensorRT Engine Builder ===\n";
    std::cout << "TensorRT version : "
              << NV_TENSORRT_MAJOR << '.'
              << NV_TENSORRT_MINOR << '.'
              << NV_TENSORRT_PATCH << '\n';
    std::cout << "ONNX input       : " << onnx_path   << '\n';
    std::cout << "Engine output    : " << engine_path << '\n';
    std::cout << "================================\n\n";

    Logger logger;

    // ── Builder ───────────────────────────────────────────────────────────────
    TrtPtr<nvinfer1::IBuilder> builder{
        nvinfer1::createInferBuilder(logger)
    };
    if (!builder)
        throw std::runtime_error("Failed to create IBuilder");

    // In TRT 10 explicit batch is the default; pass 0 (kEXPLICIT_BATCH is
    // deprecated but its value is 0, so this is equivalent and warning-free).
    TrtPtr<nvinfer1::INetworkDefinition> network{
        builder->createNetworkV2(0)
    };
    if (!network)
        throw std::runtime_error("Failed to create INetworkDefinition");

    // ── Config ────────────────────────────────────────────────────────────────
    TrtPtr<nvinfer1::IBuilderConfig> config{
        builder->createBuilderConfig()
    };
    if (!config)
        throw std::runtime_error("Failed to create IBuilderConfig");

    // 1 GB workspace
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    std::cout << "[Builder] Workspace limit : 1 GB\n";

    // ── ONNX Parser ───────────────────────────────────────────────────────────
    TrtPtr<nvonnxparser::IParser> parser{
        nvonnxparser::createParser(*network, logger)
    };
    if (!parser)
        throw std::runtime_error("Failed to create IParser");

    std::cout << "[Parser] Parsing " << onnx_path << " ...\n";
    const bool parsed = parser->parseFromFile(
        onnx_path.c_str(),
        static_cast<int>(nvinfer1::ILogger::Severity::kWARNING));

    if (!parsed) {
        for (int i = 0; i < parser->getNbErrors(); ++i)
            std::cerr << "  " << parser->getError(i)->desc() << '\n';
        throw std::runtime_error("ONNX parsing failed");
    }
    std::cout << "[Parser] OK — network inputs  : " << network->getNbInputs()  << '\n';
    std::cout << "[Parser] OK — network outputs : " << network->getNbOutputs() << '\n';

    // ── Optimization Profile (required for any dynamic axis) ──────────────────
    // The ONNX was exported with a dynamic batch dimension.  TRT needs an
    // explicit profile that bounds every dynamic dimension with (min, opt, max).
    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();

    for (int i = 0; i < network->getNbInputs(); ++i) {
        const nvinfer1::ITensor* inp  = network->getInput(i);
        const nvinfer1::Dims    dims  = inp->getDimensions();

        // Build concrete Dims by substituting -1 (dynamic) with the opt value.
        // For ResNet18: (batch, 3, 224, 224)  –  only batch is dynamic.
        nvinfer1::Dims min_dims = dims, opt_dims = dims, max_dims = dims;
        for (int d = 0; d < dims.nbDims; ++d) {
            if (dims.d[d] < 0) {     // -1 marks a dynamic dimension
                min_dims.d[d] = 1;
                opt_dims.d[d] = 1;   // optimise for batch=1
                max_dims.d[d] = 8;   // support up to batch=8
            }
        }

        profile->setDimensions(inp->getName(),
                               nvinfer1::OptProfileSelector::kMIN, min_dims);
        profile->setDimensions(inp->getName(),
                               nvinfer1::OptProfileSelector::kOPT, opt_dims);
        profile->setDimensions(inp->getName(),
                               nvinfer1::OptProfileSelector::kMAX, max_dims);

        std::cout << "[Profile] input[" << i << "] '" << inp->getName()
                  << "' — batch min=1 opt=1 max=8\n";
    }
    config->addOptimizationProfile(profile);

    // ── Build serialized engine ───────────────────────────────────────────────
    std::cout << "[Builder] Building serialized engine (this may take a while) ...\n";

    TrtPtr<nvinfer1::IHostMemory> serialized{
        builder->buildSerializedNetwork(*network, *config)
    };
    if (!serialized || serialized->size() == 0)
        throw std::runtime_error("buildSerializedNetwork failed");

    std::cout << "[Builder] Engine size : "
              << serialized->size() / 1024 << " KB\n";

    // ── Save to disk ──────────────────────────────────────────────────────────
    save_engine(*serialized, engine_path);
    std::cout << "\n[Builder] Engine saved to: " << engine_path << "\n\nDone.\n";

    return EXIT_SUCCESS;
}
