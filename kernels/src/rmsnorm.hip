#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../include/rmsnorm.h"

__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ __half from_float_h(float v) { return __float2half(v); }

__device__ __forceinline__ float warpReduceSum(float val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down(val, offset);
    }
    return val;
}

__device__ __forceinline__ float blockReduceSum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    val = warpReduceSum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / warpSize) ? shared[lane] : 0.0f;

    if (wid == 0) {
        val = warpReduceSum(val);
    }
    return val;
}

__global__ void rmsnorm_kernel_f16(const __half* __restrict__ input,
                                   const __half* __restrict__ weight,
                                   __half* __restrict__ output,
                                   const float eps,
                                   const int hidden_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    const __half* in_row = input + row * hidden_size;
    __half* out_row = output + row * hidden_size;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = to_float(in_row[i]);
        sum_sq += val * val;
    }

    float total_sum_sq = blockReduceSum(sum_sq);

    __shared__ float rsqrt_var;
    if (tid == 0) {
        float variance = total_sum_sq / hidden_size;
        rsqrt_var = rsqrtf(variance + eps);
    }
    __syncthreads();

    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = to_float(in_row[i]);
        float out_val = val * rsqrt_var * to_float(weight[i]);
        out_row[i] = from_float_h(out_val);
    }
}

void launch_rmsnorm_f16(const void* input, const void* weight, void* output, int batch_tokens, int hidden_size, float eps) {
    int tpb = 256;
    if (hidden_size > 512) tpb = 1024;
    else if (hidden_size > 256) tpb = 512;

    hipLaunchKernelGGL(rmsnorm_kernel_f16, dim3(batch_tokens), dim3(tpb), 0, 0, 
        reinterpret_cast<const __half*>(input), 
        reinterpret_cast<const __half*>(weight), 
        reinterpret_cast<__half*>(output), 
        eps, hidden_size);
}
