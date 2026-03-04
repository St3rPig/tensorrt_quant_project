#pragma once

// yolo_calibrator.h
// IInt8EntropyCalibrator2 for YOLO11n PTQ — synthetic 640×640 input.
// Mirrors ResNetCalibrator (include/calibrator.h) but for 640×640 images.

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

class YoloCalibrator : public nvinfer1::IInt8EntropyCalibrator2
{
public:
    YoloCalibrator(int         batch_size,
                   int         n_calib_batches,
                   std::string cache_path);
    ~YoloCalibrator() noexcept;

    YoloCalibrator(const YoloCalibrator&)            = delete;
    YoloCalibrator& operator=(const YoloCalibrator&) = delete;

    int32_t     getBatchSize()  const noexcept override;
    bool        getBatch(void* bindings[], const char* names[],
                         int32_t nbBindings) noexcept override;
    const void* readCalibrationCache(std::size_t& length) noexcept override;
    void        writeCalibrationCache(const void* ptr,
                                      std::size_t length) noexcept override;

private:
    int         batch_size_;
    int         n_calib_batches_;
    int         current_batch_{0};
    std::string cache_path_;

    std::vector<char>  cache_data_;
    void*              gpu_input_{nullptr};
    size_t             input_bytes_{0};
    std::vector<float> cpu_buf_;

    std::mt19937 rng_{42};
    std::uniform_real_distribution<float> dist_{0.0f, 1.0f};

    // YOLO11n input geometry (fixed 640×640).
    static constexpr int kC = 3;
    static constexpr int kH = 640;
    static constexpr int kW = 640;

    // ImageNet normalisation — same preprocessing as real inference.
    static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float kStd[3]  = {0.229f, 0.224f, 0.225f};
};
