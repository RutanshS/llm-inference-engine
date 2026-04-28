#pragma once

#include "tensor.h"
#include "memory.h"
#include "gemm.h"
#include "weight_loader.h"

// FP16 KV cache: (num_kv_heads, max_seq_len, head_dim) per K and V.
// TODO: explore block-based paged allocation for multi-user serving.

class KVCache {
public:
    virtual ~KVCache() = default;

    virtual void append(const Tensor& k, const Tensor& v) = 0;
    virtual Tensor get_keys() = 0;
    virtual Tensor get_values() = 0;
    virtual int seq_len() const = 0;
};

class NativeKVCache : public KVCache {
public:
    NativeKVCache(int num_kv_heads, int max_seq_len, int head_dim, MemoryManager& mem);

    void append(const Tensor& k, const Tensor& v) override;
    Tensor get_keys() override;
    Tensor get_values() override;
    int seq_len() const override { return seq_pos_; }

private:
    Tensor k_cache_, v_cache_;
    int num_kv_heads_, max_seq_len_, head_dim_;
    int seq_pos_ = 0;
};
