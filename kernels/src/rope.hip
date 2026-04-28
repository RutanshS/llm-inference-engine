#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../include/rope.h"

__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ __half from_float_h(float v) { return __float2half(v); }

__global__ void rope_kernel_f16(
    __half* __restrict__ q, 
    __half* __restrict__ k, 
    const int64_t* __restrict__ pos, 
    const float* __restrict__ inv_freq,
    const int batch_seq_tokens, 
    const int num_q_heads, 
    const int num_kv_heads, 
    const int head_dim
) {
    // One block per token, one thread per complex pair
    int token_idx = blockIdx.x;
    if (token_idx >= batch_seq_tokens) return;
    
    int position = pos[token_idx];
    int pair_idx = threadIdx.x;
    if (pair_idx >= head_dim / 2) return;

    float freq = inv_freq[pair_idx];
    float theta = position * freq;

    float cos_val, sin_val;
    __sincosf(theta, &sin_val, &cos_val);

    for (int h = 0; h < num_q_heads; h++) {
        int base_idx = token_idx * (num_q_heads * head_dim) + h * head_dim;
        int idx1 = base_idx + pair_idx;
        int idx2 = base_idx + pair_idx + (head_dim / 2);
        
        float x1 = to_float(q[idx1]);
        float x2 = to_float(q[idx2]);
        
        q[idx1] = from_float_h(x1 * cos_val - x2 * sin_val);
        q[idx2] = from_float_h(x2 * cos_val + x1 * sin_val);
    }

    for (int h = 0; h < num_kv_heads; h++) {
        int base_idx = token_idx * (num_kv_heads * head_dim) + h * head_dim;
        int idx1 = base_idx + pair_idx;
        int idx2 = base_idx + pair_idx + (head_dim / 2);
        
        float x1 = to_float(k[idx1]);
        float x2 = to_float(k[idx2]);
        
        k[idx1] = from_float_h(x1 * cos_val - x2 * sin_val);
        k[idx2] = from_float_h(x2 * cos_val + x1 * sin_val);
    }
}

void launch_rope_f16(void* q, void* k, const int64_t* pos, const float* inv_freq, int batch_seq_tokens, int num_q_heads, int num_kv_heads, int head_dim) {
    int threads = head_dim / 2;
    hipLaunchKernelGGL(rope_kernel_f16, dim3(batch_seq_tokens), dim3(threads), 0, 0, 
        reinterpret_cast<__half*>(q), 
        reinterpret_cast<__half*>(k), pos, inv_freq, batch_seq_tokens, num_q_heads, num_kv_heads, head_dim);
}
