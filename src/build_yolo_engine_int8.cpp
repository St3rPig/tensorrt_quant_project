// build_yolo_engine_int8.cpp — YOLO11n INT8 PTQ TRT engine builder.
// Uses YoloCalibrator (512 synthetic 640×640 batches) for scale calibration.
//
// Usage: ./build/trt_yolo_builder_int8 [onnx] [engine_out] [cache_out]
// Defaults: models/yolo11n.onnx  models/yolo11n_int8.engine  models/yolo11n_int8.cache

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#include "trt_utils.h"
#include "yolo_calibrator.h"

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
    const std::string engine_path = (argc > 2) ? argv[2] : "models/yolo11n_int8.engine";
    const std::string cache_path  = (argc > 3) ? argv[3] : "models/yolo11n_int8.cache";

    std::cout << "=== YOLO11n TRT INT8 Engine Builder ===\n";
    std::cout << "TensorRT : " << NV_TENSORRT_MAJOR << '.' << NV_TENSORRT_MINOR << '.' << NV_TENSORRT_PATCH << '\n';
    std::cout << "ONNX     : " << onnx_path   << '\n';
    std::cout << "Output   : " << engine_path << '\n';
    std::cout << "Cache    : " << cache_path  << '\n';
    std::cout << "========================================\n\n";

    Logger logger(nvinfer1::ILogger::Severity::kWARNING);

    TrtPtr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
    if (!builder) throw std::runtime_error("createInferBuilder failed");

    TrtPtr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(0)};
    if (!network) throw std::runtime_error("createNetworkV2 failed");

    TrtPtr<nvinfer1::IBuilderConfig> config{builder->createBuilderConfig()};
    if (!config) throw std::runtime_error("createBuilderConfig failed");

    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);

    // ── INT8 + calibrator ─────────────────────────────────────────────────────
    // 512 synthetic batches × batch=1 = 512 calibration images.
    YoloCalibrator calibrator(/*batch_size=*/1, /*n_calib_batches=*/512, cache_path);

    config->setFlag(nvinfer1::BuilderFlag::kINT8);
    config->setInt8Calibrator(&calibrator);
    std::cout << "[Builder] Precision : INT8 (PTQ, IInt8EntropyCalibrator2)\n";

    TrtPtr<nvonnxparser::IParser> parser{nvonnxparser::createParser(*network, logger)};
    if (!parser) throw std::runtime_error("createParser failed");

    if (!parser->parseFromFile(onnx_path.c_str(),
            static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        for (int i = 0; i < parser->getNbErrors(); ++i)
            std::cerr << parser->getError(i)->desc() << '\n';
        throw std::runtime_error("ONNX parsing failed");
    }
    std::cout << "[Parser] OK\n";

    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
    profile->setDimensions("images", nvinfer1::OptProfileSelector::kMIN, {4, {1, 3, 640, 640}});
    profile->setDimensions("images", nvinfer1::OptProfileSelector::kOPT, {4, {1, 3, 640, 640}});
    profile->setDimensions("images", nvinfer1::OptProfileSelector::kMAX, {4, {4, 3, 640, 640}});
    config->addOptimizationProfile(profile);
    std::cout << "[Profile] batch min=1 opt=1 max=4 | H=W=640 fixed\n";

    std::cout << "\n[Builder] Building INT8 engine (calibration runs here) ...\n";
    TrtPtr<nvinfer1::IHostMemory> serialized{builder->buildSerializedNetwork(*network, *config)};
    if (!serialized || serialized->size() == 0)
        throw std::runtime_error("buildSerializedNetwork failed");

    std::cout << "[Builder] Engine size : " << serialized->size() / 1024 << " KB\n";
    save_engine(*serialized, engine_path);
    std::cout << "[Builder] Saved to: " << engine_path << "\nDone.\n";
    return EXIT_SUCCESS;
}

#pragma GCC diagnostic pop
