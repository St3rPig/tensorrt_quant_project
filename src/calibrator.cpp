// calibrator.cpp
// ResNetCalibrator — synthetic-data INT8 calibrator for ResNet18.

// The IInt8Calibrator family and BuilderFlag::kINT8 are deprecated in TRT 10.1
// (superseded by explicit Q/DQ quantization).  They remain fully functional in
// TRT 10.15.1.  Suppress the deprecation noise so -Wall/-Wextra stay clean.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#include "calibrator.h"

#include <cuda_runtime.h>

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

// ── constexpr out-of-line definitions (required pre-C++17 inline) ─────────────
constexpr float ResNetCalibrator::kMean[3];
constexpr float ResNetCalibrator::kStd[3];

// ── Constructor ───────────────────────────────────────────────────────────────

ResNetCalibrator::ResNetCalibrator(int         batch_size,
                                   int         n_calib_batches,
                                   std::string cache_path)
    : batch_size_{batch_size}
    , n_calib_batches_{n_calib_batches}
    , cache_path_{std::move(cache_path)}
{
    // One GPU buffer, reused every getBatch() call.
    input_bytes_ = static_cast<size_t>(batch_size_) *
                   kC * kH * kW * sizeof(float);

    cudaError_t err = cudaMalloc(&gpu_input_, input_bytes_);
    if (err != cudaSuccess)
        throw std::runtime_error(
            std::string("ResNetCalibrator: cudaMalloc failed — ") +
            cudaGetErrorString(err));

    cpu_buf_.resize(input_bytes_ / sizeof(float));

    std::cout << "[Calibrator] batch_size=" << batch_size_
              << "  n_batches="             << n_calib_batches_
              << "  input_bytes="           << input_bytes_ / 1024 << " KB"
              << "  cache=" << cache_path_  << '\n';
}

// ── Destructor ────────────────────────────────────────────────────────────────

ResNetCalibrator::~ResNetCalibrator() noexcept
{
    if (gpu_input_)
        cudaFree(gpu_input_);
}

// ── getBatchSize ──────────────────────────────────────────────────────────────

int32_t ResNetCalibrator::getBatchSize() const noexcept
{
    return batch_size_;
}

// ── getBatch ──────────────────────────────────────────────────────────────────
//
// Called by TRT for each calibration batch.
// Returns true while data is available; returning false signals end-of-dataset.

bool ResNetCalibrator::getBatch(void*       bindings[],
                                const char* /*names*/[],
                                int32_t     /*nbBindings*/) noexcept
{
    if (current_batch_ >= n_calib_batches_)
        return false;

    // ── Generate synthetic input ──────────────────────────────────────────────
    // Layout: NCHW  (batch × channel × H × W)
    // For each pixel: draw U[0,1], apply ImageNet normalisation:
    //   normalised = (pixel - mean[c]) / std[c]
    // This reproduces the exact value range seen during real inference.

    const int spatial = kH * kW;
    const int batch_spatial = batch_size_ * spatial;

    for (int c = 0; c < kC; ++c) {
        float* dst = cpu_buf_.data() + static_cast<ptrdiff_t>(c * batch_spatial);
        for (int i = 0; i < batch_spatial; ++i)
            dst[i] = (dist_(rng_) - kMean[c]) / kStd[c];
    }

    // Upload to GPU.
    cudaError_t err = cudaMemcpy(gpu_input_, cpu_buf_.data(),
                                 input_bytes_, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "[Calibrator] cudaMemcpy failed: "
                  << cudaGetErrorString(err) << '\n';
        return false;
    }

    // ResNet18 has a single input — bind index 0.
    bindings[0] = gpu_input_;

    ++current_batch_;

    if (current_batch_ % 64 == 0 || current_batch_ == n_calib_batches_)
        std::cout << "[Calibrator] batch " << current_batch_
                  << " / " << n_calib_batches_ << '\n';

    return true;
}

// ── readCalibrationCache ──────────────────────────────────────────────────────
//
// Called by TRT before starting calibration.
// If a valid cache is returned TRT skips the data-driven pass entirely.

const void* ResNetCalibrator::readCalibrationCache(std::size_t& length) noexcept
{
    // Lazy-load: try to open the cache file once.
    if (cache_data_.empty()) {
        std::ifstream ifs(cache_path_, std::ios::binary | std::ios::ate);
        if (ifs) {
            const auto sz = ifs.tellg();
            ifs.seekg(0);
            cache_data_.resize(static_cast<size_t>(sz));
            if (ifs.read(cache_data_.data(), sz)) {
                std::cout << "[Calibrator] Cache loaded from "
                          << cache_path_ << " (" << sz << " bytes) — "
                          << "skipping calibration pass.\n";
            } else {
                cache_data_.clear();
            }
        }
    }

    if (cache_data_.empty()) {
        length = 0;
        return nullptr;          // No cache → TRT runs full calibration.
    }

    length = cache_data_.size();
    return cache_data_.data();
}

// ── writeCalibrationCache ─────────────────────────────────────────────────────
//
// Called by TRT after calibration completes.
// Persist the scale-factor table so future builds can skip calibration.

void ResNetCalibrator::writeCalibrationCache(const void*  ptr,
                                              std::size_t  length) noexcept
{
    std::ofstream ofs(cache_path_, std::ios::binary);
    if (!ofs) {
        std::cerr << "[Calibrator] Cannot write cache to " << cache_path_ << '\n';
        return;
    }
    ofs.write(static_cast<const char*>(ptr),
              static_cast<std::streamsize>(length));
    if (ofs)
        std::cout << "[Calibrator] Cache saved to "
                  << cache_path_ << " (" << length << " bytes).\n";
    else
        std::cerr << "[Calibrator] Cache write error: " << cache_path_ << '\n';
}

#pragma GCC diagnostic pop
