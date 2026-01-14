#pragma once
#include <cuda_runtime.h>

// ================= Module =================

struct Module {
    float* d_weights;
    int numel;

    void infer(
        const float* d_input,
        float* d_output,
        cudaStream_t stream
    );
};


