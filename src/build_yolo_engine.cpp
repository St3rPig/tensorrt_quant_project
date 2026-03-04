// build_yolo_engine.cpp
// Builds a TensorRT FP32 engine from models/yolo11n.onnx.
//
// Key difference from ResNet builder: YOLO11n ONNX exports THREE symbolic dims
// (batch, height, width).  The optimization profile fixes H=W=640 and lets
// batch vary 1-4.
//
// Usage (from project root):
//   ./build/trt_yolo_builder [onnx] [engine_out]
// Defaults:
//   onnx       = models/yolo11n.onnx
//   engine_out = models/yolo11n_fp32.engine

#include "trt_utils.h"

#include <NvInfer.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char* argv[])
{
    const std::string onnx_path   = (argc > 1) ? argv[1] : "models/yolo11n.onnx";
    const std::string engine_path = (argc > 2) ? argv[2] : "models/yolo11n_fp32.engine";

    std::cout << "=== YOLO11n TRT FP32 Engine Builder ===\n";
    std::cout << "TensorRT version : "
              << NV_TENSORRT_MAJOR << '.' << NV_TENSORRT_MINOR << '.' << NV_TENSORRT_PATCH << '\n';
    std::cout << "ONNX input       : " << onnx_path   << '\n';
    std::cout << "Engine output    : " << engine_path << '\n';
    std::cout << "=======================================\n\n";

    // Show INFO during build so we can monitor calibration / fusion progress.
    Logger logger(nvinfer1::ILogger::Severity::kINFO);

    // ── Builder + Network ─────────────────────────────────────────────────────
    TrtPtr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
    if (!builder) throw std::runtime_error("Failed to create IBuilder");

    TrtPtr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(0)};
    if (!network) throw std::runtime_error("Failed to create INetworkDefinition");

    // ── Config ────────────────────────────────────────────────────────────────
    TrtPtr<nvinfer1::IBuilderConfig> config{builder->createBuilderConfig()};
    if (!config) throw std::runtime_error("Failed to create IBuilderConfig");

    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    std::cout << "[Builder] Workspace : 1 GB\n";
    std::cout << "[Builder] Precision : FP32\n";

    // ── ONNX Parser ───────────────────────────────────────────────────────────
    TrtPtr<nvonnxparser::IParser> parser{nvonnxparser::createParser(*network, logger)};
    if (!parser) throw std::runtime_error("Failed to create IParser");

    std::cout << "[Parser] Parsing " << onnx_path << " ...\n";
    if (!parser->parseFromFile(onnx_path.c_str(),
            static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        for (int i = 0; i < parser->getNbErrors(); ++i)
            std::cerr << "  " << parser->getError(i)->desc() << '\n';
        throw std::runtime_error("ONNX parsing failed");
    }
    std::cout << "[Parser] OK — inputs: " << network->getNbInputs()
              << "  outputs: "            << network->getNbOutputs() << '\n';

    // ── Optimization Profile ──────────────────────────────────────────────────
    // YOLO11 ONNX symbolic dims: (batch, height, width).
    // Strategy: fix H=W=640 (standard COCO inference size); let batch vary 1-4.
    // This avoids 2-D dynamic profile complexity while keeping batch flexibility.
    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();

    const nvinfer1::Dims4 min_dims{1, 3, 640, 640};
    const nvinfer1::Dims4 opt_dims{1, 3, 640, 640};
    const nvinfer1::Dims4 max_dims{4, 3, 640, 640};

    profile->setDimensions("images", nvinfer1::OptProfileSelector::kMIN, min_dims);
    profile->setDimensions("images", nvinfer1::OptProfileSelector::kOPT, opt_dims);
    profile->setDimensions("images", nvinfer1::OptProfileSelector::kMAX, max_dims);
    config->addOptimizationProfile(profile);

    std::cout << "[Profile] 'images' batch min=1 opt=1 max=4 | H=W=640 fixed\n";

    // ── Build ─────────────────────────────────────────────────────────────────
    std::cout << "[Builder] Building FP32 engine (may take ~15-30s) ...\n";

    TrtPtr<nvinfer1::IHostMemory> serialized{
        builder->buildSerializedNetwork(*network, *config)
    };
    if (!serialized || serialized->size() == 0)
        throw std::runtime_error("buildSerializedNetwork failed");

    std::cout << "[Builder] Engine size : " << serialized->size() / 1024 << " KB\n";
    save_engine(*serialized, engine_path);
    std::cout << "\n[Builder] Engine saved to: " << engine_path << "\nDone.\n";

    return EXIT_SUCCESS;
}
