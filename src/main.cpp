#include "dummy_kernel.h"

#include <cstdio>
#include <cuda_runtime.h>
#include <NvInferVersion.h>

static void print_cuda_device_info()
{
    int device_count = 0;
    cudaGetDeviceCount(&device_count);

    printf("=== CUDA Device Info ===\n");
    printf("Visible devices: %d\n", device_count);

    for (int i = 0; i < device_count; ++i) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, i);
        printf("  [%d] %s  (SM %d.%d)  %.0f MB global mem\n",
               i, prop.name, prop.major, prop.minor,
               static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0));
    }
    printf("========================\n\n");
}

static void print_tensorrt_version()
{
    printf("=== TensorRT Info ===\n");
    printf("Compiled against : %d.%d.%d\n",
           NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH);
    printf("=====================\n\n");
}

int main()
{
    printf("trt_quant_engine – TensorRT Quantization Project\n\n");

    print_cuda_device_info();
    print_tensorrt_version();

    printf("Launching hello kernel: 2 blocks x 4 threads\n");
    launch_hello_kernel(/*grid_size=*/2, /*block_size=*/4);
    printf("\nDone.\n");

    return 0;
}
