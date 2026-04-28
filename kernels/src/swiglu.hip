#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../include/swiglu.h"

__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ __half from_float_h(float v) { return __float2half(v); }

__global__ void swiglu_kernel_f16(__half* __restrict__ gate, const __half* __restrict__ up, const int64_t numel) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    
    float g = to_float(gate[idx]);
    float u = to_float(up[idx]);
    
    // SiLU(x) = x * sigmoid(x)
    float sig = 1.0f / (1.0f + expf(-g));
    gate[idx] = from_float_h(g * sig * u);
}

void launch_swiglu_f16(void* gate, const void* up, int64_t numel) {
    int threads = 256;
    int blocks = (numel + threads - 1) / threads;
    hipLaunchKernelGGL(swiglu_kernel_f16, dim3(blocks), dim3(threads), 0, 0, 
        reinterpret_cast<__half*>(gate), 
        reinterpret_cast<const __half*>(up), numel);
}
