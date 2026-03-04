#include "dummy_kernel.h"

#include <cstdio>
#include <cuda_runtime.h>

// ── Kernel ───────────────────────────────────────────────────────────────────
__global__ void hello_kernel()
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    printf("[GPU] Hello from block %d, thread %d  (global tid = %d)\n",
           blockIdx.x, threadIdx.x, tid);
}

// ── Host-side launcher ───────────────────────────────────────────────────────
void launch_hello_kernel(int grid_size, int block_size)
{
    hello_kernel<<<grid_size, block_size>>>();

    // Wait for all GPU threads to finish before returning to the host.
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaDeviceSynchronize failed: %s\n",
                cudaGetErrorString(err));
    }
}
