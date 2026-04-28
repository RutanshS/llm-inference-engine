#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include "../include/flash_decode.h"

__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ __half from_float_h(float v) { return __float2half(v); }

__device__ __forceinline__ float warpReduceSum(float val) {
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
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / warpSize) ? shared[lane] : 0.0f;
    val = warpReduceSum(val);
    return val;
}

// Online softmax FlashDecode — single-pass attention for seq_len=1 decode
__global__ void flash_decode_kernel_f16(
    const __half* __restrict__ q, 
    const __half* __restrict__ k, 
    const __half* __restrict__ v, 
    __half* __restrict__ out, 
    int num_heads, 
    int num_kv_heads, 
    int seq_len, 
    int max_seq_len,
    int head_dim,
    float scale
) {
    int batch_head_idx = blockIdx.x;
    int b = batch_head_idx / num_heads;
    int h = batch_head_idx % num_heads;
    int tid = threadIdx.x; 
    
    int num_groups = num_heads / num_kv_heads;
    int kv_h = h / num_groups;
    
    int q_idx = b * (num_heads * head_dim) + h * head_dim + tid;
    float q_val = (tid < head_dim) ? to_float(q[q_idx]) : 0.0f;
    
    float m_prev = -1e20f;
    float l_prev = 0.0f;
    float o_acc = 0.0f;
    
    for (int s = 0; s < seq_len; s++) {
        // K/V layout: (num_kv_heads, max_seq_len, head_dim)
        int k_idx = b * (num_kv_heads * max_seq_len * head_dim) + kv_h * (max_seq_len * head_dim) + s * head_dim + tid;
        float k_val = (tid < head_dim) ? to_float(k[k_idx]) : 0.0f;
        
        float dot = q_val * k_val;
        float S_s = blockReduceSum(dot) * scale;
        
        __shared__ float s_S_s;
        if (tid == 0) s_S_s = S_s;
        __syncthreads();
        S_s = s_S_s;
        
        float m_new = fmaxf(m_prev, S_s);
        float alpha = expf(m_prev - m_new);
        float p = expf(S_s - m_new);
        float l_new = l_prev * alpha + p;

        int v_idx = b * (num_kv_heads * max_seq_len * head_dim) + kv_h * (max_seq_len * head_dim) + s * head_dim + tid;
        float v_val = (tid < head_dim) ? to_float(v[v_idx]) : 0.0f;
        
        o_acc = o_acc * alpha + p * v_val;
        
        m_prev = m_new;
        l_prev = l_new;
    }
    
    if (tid < head_dim) {
        float out_val = o_acc / l_prev;
        int out_idx = b * (num_heads * head_dim) + h * head_dim + tid;
        out[out_idx] = from_float_h(out_val);
    }
}

void launch_flash_decode_f16(const void* q, const void* k, const void* v, void* out, 
                             int batch, int num_heads, int num_kv_heads, int seq_len, int max_seq_len, int head_dim) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int grid = batch * num_heads;
    hipLaunchKernelGGL(flash_decode_kernel_f16, dim3(grid), dim3(head_dim), 0, 0, 
                       reinterpret_cast<const __half*>(q), 
                       reinterpret_cast<const __half*>(k), 
                       reinterpret_cast<const __half*>(v), 
                       reinterpret_cast<__half*>(out), 
                       num_heads, num_kv_heads, seq_len, max_seq_len, head_dim, scale);
}
