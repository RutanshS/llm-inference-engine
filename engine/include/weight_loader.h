#pragma once

#include "tensor.h"
#include "memory.h"
#include <string>
#include <vector>
#include <unordered_map>

// Safetensors binary parser + weight structures.
//
// Format: [8B header_len LE] [JSON header] [raw tensor data]
// BF16 → FP16 at load time (RDNA2 has no hardware BF16 GEMM).
// GPTQ INT4: qweight/qzeros stored as int32, scales as FP16.

struct ModelConfig {
    int num_hidden_layers = 28;
    int hidden_size = 1536;
    int num_attention_heads = 12;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int intermediate_size = 8960;
    int vocab_size = 151936;
    int max_position_embeddings = 131072;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool attention_bias = true;
    bool is_quantized = false;
    int quant_bits = 4;
    int quant_group_size = 128;

    int num_kv_groups() const { return num_attention_heads / num_key_value_heads; }

    static ModelConfig from_json(const std::string& config_path);
    void print() const;
};

// GPTQ packed weights for one linear layer
struct QuantizedLinearWeights {
    Tensor qweight;   // int32, (in/pack, out)
    Tensor qzeros;    // int32, (groups, out/pack)
    Tensor scales;    // fp16,  (groups, out)
    Tensor g_idx;     // int32, (in,)
    int in_features = 0;
    int out_features = 0;
    bool loaded() const { return !qweight.empty(); }
};

struct LayerWeights {
    // FP16 path (Qwen2)
    Tensor q_proj, k_proj, v_proj, o_proj;
    Tensor q_bias, k_bias, v_bias;

    // GPTQ path (Qwen3 INT4)
    QuantizedLinearWeights q_proj_q, k_proj_q, v_proj_q, o_proj_q;
    QuantizedLinearWeights gate_proj_q, up_proj_q, down_proj_q;

    // QK-Norm (Qwen3)
    Tensor q_norm, k_norm;

    Tensor input_layernorm, post_attention_layernorm;

    // FP16 MLP fallback
    Tensor gate_proj, up_proj, down_proj;
};

struct ModelWeights {
    Tensor embed_tokens;
    std::vector<LayerWeights> layers;
    Tensor final_norm;
    Tensor lm_head;

    size_t total_bytes() const;
};

ModelConfig load_config(const std::string& model_dir);
ModelWeights load_weights(const std::string& model_dir, const ModelConfig& config, MemoryManager& mem);
