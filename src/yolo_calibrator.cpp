// yolo_calibrator.cpp
// Synthetic INT8 calibrator for YOLO11n (640×640 input).

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#include "yolo_calibrator.h"

#include <cuda_runtime.h>

#include <fstream>
#include <iostream>
#include <stdexcept>

constexpr float YoloCalibrator::kMean[3];
constexpr float YoloCalibrator::kStd[3];

// ── Constructor ───────────────────────────────────────────────────────────────

YoloCalibrator::YoloCalibrator(int         batch_size,
                               int         n_calib_batches,
                               std::string cache_path)
    : batch_size_{batch_size}
    , n_calib_batches_{n_calib_batches}
    , cache_path_{std::move(cache_path)}
{
    // 1 × 3 × 640 × 640 × 4 bytes = 4.69 MB per calibration batch.
    input_bytes_ = static_cast<size_t>(batch_size_) * kC * kH * kW * sizeof(float);

    cudaError_t err = cudaMalloc(&gpu_input_, input_bytes_);
    if (err != cudaSuccess)
        throw std::runtime_error(
            std::string("YoloCalibrator: cudaMalloc failed — ") +
            cudaGetErrorString(err));

    cpu_buf_.resize(input_bytes_ / sizeof(float));

    std::cout << "[YoloCalib] batch=" << batch_size_
              << "  n_batches=" << n_calib_batches_
              << "  input=" << input_bytes_ / 1024 << " KB/batch"
              << "  cache=" << cache_path_ << '\n';
}

YoloCalibrator::~YoloCalibrator() noexcept
{
    if (gpu_input_) cudaFree(gpu_input_);
}

// ── getBatchSize ──────────────────────────────────────────────────────────────

int32_t YoloCalibrator::getBatchSize() const noexcept
{
    return batch_size_;
}

// ── getBatch ──────────────────────────────────────────────────────────────────

bool YoloCalibrator::getBatch(void*       bindings[],
                              const char* /*names*/[],
                              int32_t     /*nbBindings*/) noexcept
{
    if (current_batch_ >= n_calib_batches_) return false;

    const int spatial      = kH * kW;
    const int batch_spatial = batch_size_ * spatial;

    for (int c = 0; c < kC; ++c) {
        float* dst = cpu_buf_.data() + static_cast<ptrdiff_t>(c * batch_spatial);
        for (int i = 0; i < batch_spatial; ++i)
            dst[i] = (dist_(rng_) - kMean[c]) / kStd[c];
    }

    cudaError_t err = cudaMemcpy(gpu_input_, cpu_buf_.data(),
                                 input_bytes_, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "[YoloCalib] cudaMemcpy failed: " << cudaGetErrorString(err) << '\n';
        return false;
    }

    bindings[0] = gpu_input_;
    ++current_batch_;

    if (current_batch_ % 128 == 0 || current_batch_ == n_calib_batches_)
        std::cout << "[YoloCalib] " << current_batch_
                  << " / " << n_calib_batches_ << " batches\n";

    return true;
}

// ── readCalibrationCache ──────────────────────────────────────────────────────

const void* YoloCalibrator::readCalibrationCache(std::size_t& length) noexcept
{
    if (cache_data_.empty()) {
        std::ifstream ifs(cache_path_, std::ios::binary | std::ios::ate);
        if (ifs) {
            const auto sz = ifs.tellg();
            ifs.seekg(0);
            cache_data_.resize(static_cast<size_t>(sz));
            if (ifs.read(cache_data_.data(), sz))
                std::cout << "[YoloCalib] Cache hit: " << cache_path_
                          << " (" << sz << " B) — skipping calibration.\n";
            else
                cache_data_.clear();
        }
    }
    if (cache_data_.empty()) { length = 0; return nullptr; }
    length = cache_data_.size();
    return cache_data_.data();
}

// ── writeCalibrationCache ─────────────────────────────────────────────────────

void YoloCalibrator::writeCalibrationCache(const void*  ptr,
                                            std::size_t  length) noexcept
{
    std::ofstream ofs(cache_path_, std::ios::binary);
    if (!ofs) { std::cerr << "[YoloCalib] Cannot write cache: " << cache_path_ << '\n'; return; }
    ofs.write(static_cast<const char*>(ptr), static_cast<std::streamsize>(length));
    if (ofs) std::cout << "[YoloCalib] Cache saved: " << cache_path_ << " (" << length << " B)\n";
}

#pragma GCC diagnostic pop
