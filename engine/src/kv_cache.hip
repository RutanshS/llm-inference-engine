#include "kv_cache.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstring>
#include <stdexcept>

#define HIP_CHECK(call) do {                                              \
    hipError_t err = (call);                                              \
    if (err != hipSuccess) {                                              \
        fprintf(stderr, "HIP error at %s:%d: %s\n",                      \
                __FILE__, __LINE__, hipGetErrorString(err));              \
        throw std::runtime_error(hipGetErrorString(err));                 \
    }                                                                     \
} while(0)

// --- NativeKVCache ---

NativeKVCache::NativeKVCache(int num_kv_heads, int max_seq_len, int head_dim, MemoryManager& mem)
    : num_kv_heads_(num_kv_heads), max_seq_len_(max_seq_len), head_dim_(head_dim)
{
    k_cache_ = mem.allocate({num_kv_heads, max_seq_len, head_dim}, DType::FP16);
    v_cache_ = mem.allocate({num_kv_heads, max_seq_len, head_dim}, DType::FP16);
    zero_tensor(k_cache_);
    zero_tensor(v_cache_);
}

void NativeKVCache::append(const Tensor& k, const Tensor& v) {
    int new_tokens = static_cast<int>(k.shape[1]);
    if (seq_pos_ + new_tokens > max_seq_len_)
        throw std::runtime_error("KV cache overflow");

    size_t bytes_per_token = head_dim_ * sizeof(__half);
    for (int h = 0; h < num_kv_heads_; h++) {
        const char* k_src = static_cast<const char*>(k.data)
            + h * new_tokens * head_dim_ * sizeof(__half);
        const char* v_src = static_cast<const char*>(v.data)
            + h * new_tokens * head_dim_ * sizeof(__half);

        char* k_dst = static_cast<char*>(k_cache_.data)
            + (h * max_seq_len_ + seq_pos_) * head_dim_ * sizeof(__half);
        char* v_dst = static_cast<char*>(v_cache_.data)
            + (h * max_seq_len_ + seq_pos_) * head_dim_ * sizeof(__half);

        HIP_CHECK(hipMemcpy(k_dst, k_src, new_tokens * bytes_per_token, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(v_dst, v_src, new_tokens * bytes_per_token, hipMemcpyDeviceToDevice));
    }

    seq_pos_ += new_tokens;
}

Tensor NativeKVCache::get_keys() { return k_cache_; }
Tensor NativeKVCache::get_values() { return v_cache_; }
