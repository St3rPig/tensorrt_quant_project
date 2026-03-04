#pragma once

// calibrator.h
// IInt8EntropyCalibrator2 implementation for ResNet18 PTQ calibration.
// Generates synthetic ImageNet-normalised input data (no external dataset needed).

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

// ── ResNetCalibrator ──────────────────────────────────────────────────────────
//
// Supplies `n_calib_batches` of synthetic float32 input tensors shaped
// [batch_size, 3, 224, 224].  Each pixel is drawn from U[0,1] then
// normalised with ImageNet mean/std, yielding values in ≈ [-2.5, 2.5] — the
// same range seen by the network during real inference.
//
// Calibration cache is read/written at `cache_path`.  When a valid cache
// already exists, TRT skips the calibration pass entirely on subsequent builds.

class ResNetCalibrator : public nvinfer1::IInt8EntropyCalibrator2
{
public:
    ResNetCalibrator(int         batch_size,
                     int         n_calib_batches,
                     std::string cache_path);

    ~ResNetCalibrator() noexcept;

    // Non-copyable / non-movable (owns a GPU allocation).
    ResNetCalibrator(const ResNetCalibrator&)            = delete;
    ResNetCalibrator& operator=(const ResNetCalibrator&) = delete;

    // ── IInt8Calibrator pure virtuals ─────────────────────────────────────────
    int32_t     getBatchSize()  const noexcept override;

    bool        getBatch(void*        bindings[],
                         const char*  names[],
                         int32_t      nbBindings) noexcept override;

    const void* readCalibrationCache(std::size_t& length) noexcept override;

    void        writeCalibrationCache(const void*  ptr,
                                      std::size_t  length) noexcept override;

private:
    int         batch_size_;
    int         n_calib_batches_;
    int         current_batch_{0};
    std::string cache_path_;

    // In-memory cache buffer (populated lazily by readCalibrationCache).
    std::vector<char> cache_data_;

    // GPU staging buffer — allocated once, reused every getBatch() call.
    void*  gpu_input_{nullptr};
    size_t input_bytes_{0};          // batch × 3 × 224 × 224 × 4 bytes

    // CPU buffer that feeds the GPU upload.
    std::vector<float> cpu_buf_;

    // RNG — fixed seed 42 for reproducibility.
    std::mt19937 rng_{42};
    std::uniform_real_distribution<float> dist_{0.0f, 1.0f};

    // ResNet18 input geometry (fixed).
    static constexpr int kC = 3;
    static constexpr int kH = 224;
    static constexpr int kW = 224;

    // ImageNet per-channel normalisation parameters.
    static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float kStd[3]  = {0.229f, 0.224f, 0.225f};
};
