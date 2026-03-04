// build_engine_int8.cpp
// Builds a TensorRT INT8 engine from models/resnet18.onnx using PTQ
// (Post-Training Quantization) with synthetic ImageNet-normalised calibration data.
//
// Usage (from project root):
//   ./build/trt_builder_int8 [onnx] [engine_out] [cache_out]
// Defaults:
//   onnx       = models/resnet18.onnx
//   engine_out = models/resnet18_int8.engine
//   cache_out  = models/resnet18_int8.cache

// Suppress TRT implicit-quantization deprecation warnings (API still functional
// in TRT 10.15.1; superseded by explicit Q/DQ workflow in TRT 10.1+).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#include "calibrator.h"

#include <NvInfer.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

// ── Helpers (same conventions as build_engine.cpp) ────────────────────────────

template <typename T>
using TrtPtr = std::unique_ptr<T>;

class Logger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity > Severity::kINFO) return;
        switch (severity) {
        case Severity::kINTERNAL_ERROR: std::cerr << "[TRT INTERNAL_ERROR] "; break;
        case Severity::kERROR:          std::cerr << "[TRT ERROR]          "; break;
        case Severity::kWARNING:        std::cerr << "[TRT WARNING]        "; break;
        case Severity::kINFO:           std::cout << "[TRT INFO]           "; break;
        default:                        break;
        }
        (severity <= Severity::kWARNING ? std::cerr : std::cout) << msg << '\n';
    }
};

static void save_engine(const nvinfer1::IHostMemory& mem, const std::string& path)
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
    const std::string engine_path = (argc > 2) ? argv[2] : "models/resnet18_int8.engine";
    const std::string cache_path  = (argc > 3) ? argv[3] : "models/resnet18_int8.cache";

    std::cout << "=== TensorRT INT8 Engine Builder ===\n";
    std::cout << "TensorRT version : "
              << NV_TENSORRT_MAJOR << '.' << NV_TENSORRT_MINOR << '.' << NV_TENSORRT_PATCH << '\n';
    std::cout << "ONNX input       : " << onnx_path   << '\n';
    std::cout << "Engine output    : " << engine_path << '\n';
    std::cout << "Calib cache      : " << cache_path  << '\n';
    std::cout << "====================================\n\n";

    Logger logger;

    // ── Builder + Network ─────────────────────────────────────────────────────
    TrtPtr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
    if (!builder) throw std::runtime_error("Failed to create IBuilder");

    TrtPtr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(0)};
    if (!network) throw std::runtime_error("Failed to create INetworkDefinition");

    // ── Builder config ────────────────────────────────────────────────────────
    TrtPtr<nvinfer1::IBuilderConfig> config{builder->createBuilderConfig()};
    if (!config) throw std::runtime_error("Failed to create IBuilderConfig");

    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    std::cout << "[Builder] Workspace limit : 1 GB\n";

    // ── INT8 mode + calibrator ────────────────────────────────────────────────
    // 512 synthetic batches × batch=1 = 512 calibration images.
    // TRT recommendation: 500–1000 representative samples.
    ResNetCalibrator calibrator(/*batch_size=*/1,
                                /*n_calib_batches=*/512,
                                cache_path);

    config->setFlag(nvinfer1::BuilderFlag::kINT8);
    config->setInt8Calibrator(&calibrator);
    std::cout << "[Builder] Precision : INT8 (PTQ, IInt8EntropyCalibrator2)\n";

    // ── ONNX Parser ───────────────────────────────────────────────────────────
    TrtPtr<nvonnxparser::IParser> parser{nvonnxparser::createParser(*network, logger)};
    if (!parser) throw std::runtime_error("Failed to create IParser");

    std::cout << "[Parser] Parsing " << onnx_path << " ...\n";
    const bool parsed = parser->parseFromFile(
        onnx_path.c_str(),
        static_cast<int>(nvinfer1::ILogger::Severity::kWARNING));
    if (!parsed) {
        for (int i = 0; i < parser->getNbErrors(); ++i)
            std::cerr << "  " << parser->getError(i)->desc() << '\n';
        throw std::runtime_error("ONNX parsing failed");
    }
    std::cout << "[Parser] OK — inputs: "  << network->getNbInputs()
              << "  outputs: " << network->getNbOutputs() << '\n';

    // ── Optimization Profile (same dynamic-batch setup as FP32 builder) ───────
    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();

    for (int i = 0; i < network->getNbInputs(); ++i) {
        const nvinfer1::ITensor* inp  = network->getInput(i);
        const nvinfer1::Dims    dims  = inp->getDimensions();

        nvinfer1::Dims min_dims = dims, opt_dims = dims, max_dims = dims;
        for (int d = 0; d < dims.nbDims; ++d) {
            if (dims.d[d] < 0) {
                min_dims.d[d] = 1;
                opt_dims.d[d] = 1;
                max_dims.d[d] = 8;
            }
        }
        profile->setDimensions(inp->getName(), nvinfer1::OptProfileSelector::kMIN, min_dims);
        profile->setDimensions(inp->getName(), nvinfer1::OptProfileSelector::kOPT, opt_dims);
        profile->setDimensions(inp->getName(), nvinfer1::OptProfileSelector::kMAX, max_dims);
        std::cout << "[Profile] input[" << i << "] '" << inp->getName()
                  << "' — batch min=1 opt=1 max=8\n";
    }
    config->addOptimizationProfile(profile);

    // ── Build ─────────────────────────────────────────────────────────────────
    std::cout << "\n[Builder] Building INT8 engine "
              << "(calibration runs during this step) ...\n";

    TrtPtr<nvinfer1::IHostMemory> serialized{
        builder->buildSerializedNetwork(*network, *config)
    };
    if (!serialized || serialized->size() == 0)
        throw std::runtime_error("buildSerializedNetwork failed");

    std::cout << "[Builder] Engine size : "
              << serialized->size() / 1024 << " KB\n";

    save_engine(*serialized, engine_path);
    std::cout << "\n[Builder] INT8 engine saved to: " << engine_path << "\nDone.\n";

    return EXIT_SUCCESS;
}

#pragma GCC diagnostic pop
