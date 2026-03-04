#pragma once

// trt_utils.h — header-only shared utilities for all TRT targets.
// Eliminates the Logger / TrtPtr / save_engine / read_file copy-paste
// that previously appeared in every builder and inference file.

#include <NvInfer.h>

#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// ── TrtPtr ────────────────────────────────────────────────────────────────────
// RAII wrapper for TensorRT objects.
// TRT 10 removed destroy() — objects are released with operator delete.
template <typename T>
using TrtPtr = std::unique_ptr<T>;

// ── Logger ────────────────────────────────────────────────────────────────────
// Configurable severity filter at construction time.
//   Severity::kINFO    — builders (noisy but informative)
//   Severity::kWARNING — inference benchmarks (quiet)
class Logger : public nvinfer1::ILogger
{
public:
    explicit Logger(Severity min_sev = Severity::kWARNING)
        : min_sev_{min_sev} {}

    void log(Severity sev, const char* msg) noexcept override
    {
        if (sev > min_sev_) return;
        switch (sev) {
        case Severity::kINTERNAL_ERROR: std::cerr << "[TRT INTERNAL_ERROR] "; break;
        case Severity::kERROR:          std::cerr << "[TRT ERROR]          "; break;
        case Severity::kWARNING:        std::cerr << "[TRT WARNING]        "; break;
        case Severity::kINFO:           std::cout << "[TRT INFO]           "; break;
        default:                        std::cout << "[TRT VERBOSE]        "; break;
        }
        (sev <= Severity::kWARNING ? std::cerr : std::cout) << msg << '\n';
    }

private:
    Severity min_sev_;
};

// ── save_engine ───────────────────────────────────────────────────────────────
inline void save_engine(const nvinfer1::IHostMemory& mem,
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

// ── read_file ─────────────────────────────────────────────────────────────────
inline std::vector<char> read_file(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs)
        throw std::runtime_error("Cannot open file: " + path);
    const auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<size_t>(sz));
    if (!ifs.read(buf.data(), sz))
        throw std::runtime_error("Read error: " + path);
    return buf;
}
