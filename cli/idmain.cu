#include "idmain.cuh"

// ================= CUDA kernel =================

__global__ void infer_kernel(
    const float* weights,
    const float* input,
    float* output,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        output[i] = input[i] + weights[i];
    }
}

void Module::infer(const float* d_input, float* d_output, cudaStream_t stream) {
    int threads = 256;
    int blocks = (numel + threads - 1) / threads;
    infer_kernel << <blocks, threads, 0, stream >> > (
        d_weights, d_input, d_output, numel
        );
}