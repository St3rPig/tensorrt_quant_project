#pragma once

// Launches a simple CUDA kernel that prints "Hello from GPU!" from each thread.
// grid_size  – number of CUDA blocks
// block_size – number of threads per block
void launch_hello_kernel(int grid_size, int block_size);
