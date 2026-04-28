#pragma once

#include "tensor.h"
#include "memory.h"
#include "gemm.h"
#include "weight_loader.h"
#include "kv_cache.h"
#include <vector>
#include <memory>
#include <string>

// Qwen2/Qwen3 forward pass — hipBLAS GEMM + custom HIP kernels.
// All scratch buffers pre-allocated at init; zero runtime alloc.

class Model {
public:
    Model(ModelConfig config, ModelWeights weights, MemoryManager& mem);

    // token IDs (1, seq_len) int32 → logits (1, vocab_size) fp16
    Tensor forward(const Tensor& token_ids, int seq_len);

    void reset_caches(int max_seq_len);
    int cached_seq_len() const;
    const ModelConfig& config() const { return config_; }

private:
    void embedding_lookup(const Tensor& token_ids, int seq_len, Tensor& output);
    void attention_block(int layer_idx, Tensor& hidden, int total_seq_len);
    void mlp_block(int layer_idx, Tensor& hidden);
    void init_rope_inv_freq();

    // Dequantize INT4 weights into scratch buffer, then run GEMM
    void linear_dequant(const Tensor& input, const QuantizedLinearWeights& qw, Tensor& output);

    ModelConfig config_;
    ModelWeights weights_;
    MemoryManager& mem_;
    GemmContext gemm_;

    std::vector<std::unique_ptr<KVCache>> kv_caches_;

    // RoPE inverse frequencies (GPU, fp32)
    Tensor inv_freq_;

    // Pre-allocated scratch — reused across layers
    Tensor hidden_, residual_, norm_out_;
    Tensor q_buf_, k_buf_, v_buf_, attn_out_, o_proj_out_;
    Tensor pos_ids_;
    Tensor flash_q_, flash_out_;
    Tensor gate_buf_, up_buf_, down_out_;
    Tensor logits_;

    // Dequantized weight scratch — sized for largest linear layer
    Tensor dequant_scratch_;
    // QK-Norm scratch (per-head RMSNorm on Q and K)
    Tensor qk_norm_scratch_;

    int max_batch_tokens_ = 0;
};
