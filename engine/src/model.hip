#include "model.h"
#include "rmsnorm.h"
#include "rope.h"
#include "swiglu.h"
#include "flash_decode.h"
#include "dequant.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#define HIP_CHECK(call) do {                                              \
    hipError_t err = (call);                                              \
    if (err != hipSuccess) {                                              \
        fprintf(stderr, "HIP error at %s:%d: %s\n",                      \
                __FILE__, __LINE__, hipGetErrorString(err));              \
        throw std::runtime_error(hipGetErrorString(err));                 \
    }                                                                     \
} while(0)

// --- Embedding lookup ---

__global__ void embedding_lookup_kernel(
    const __half* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    __half* __restrict__ output,
    int hidden_size
) {
    int token_pos = blockIdx.x;
    int dim = threadIdx.x + blockIdx.y * blockDim.x;
    if (dim >= hidden_size) return;

    int token_id = token_ids[token_pos];
    output[token_pos * hidden_size + dim] = embed_table[token_id * hidden_size + dim];
}

// --- Causal softmax (prefill path only, decode uses FlashDecode) ---

__global__ void causal_softmax_kernel(
    __half* __restrict__ scores,
    int seq_q, int seq_k, int total_cached
) {
    int bh = blockIdx.x;
    int sq = blockIdx.y;
    int tid = threadIdx.x;

    __half* row = scores + bh * seq_q * seq_k + sq * seq_k;
    int max_attend = total_cached + sq + 1;

    // Warp-reduce max for numerical stability
    float max_val = -1e20f;
    for (int j = tid; j < seq_k; j += blockDim.x) {
        if (j < max_attend)
            max_val = fmaxf(max_val, __half2float(row[j]));
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        max_val = fmaxf(max_val, __shfl_down(max_val, offset));

    __shared__ float s_max;
    if (tid == 0) s_max = max_val;
    __syncthreads();
    max_val = s_max;

    // Exp + sum
    float sum = 0.0f;
    for (int j = tid; j < seq_k; j += blockDim.x) {
        if (j < max_attend) {
            float v = expf(__half2float(row[j]) - max_val);
            row[j] = __float2half(v);
            sum += v;
        } else {
            row[j] = __float2half(0.0f);
        }
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        sum += __shfl_down(sum, offset);

    __shared__ float s_sum;
    if (tid == 0) s_sum = sum;
    __syncthreads();
    sum = s_sum;

    float inv_sum = 1.0f / (sum + 1e-8f);
    for (int j = tid; j < seq_k; j += blockDim.x)
        row[j] = __float2half(__half2float(row[j]) * inv_sum);
}

// --- Residual add ---

__global__ void add_residual_kernel(
    __half* __restrict__ output,
    const __half* __restrict__ residual,
    int numel
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel)
        output[idx] = __float2half(__half2float(output[idx]) + __half2float(residual[idx]));
}

static void add_residual(Tensor& output, const Tensor& residual) {
    int n = static_cast<int>(output.numel());
    int threads = 256;
    hipLaunchKernelGGL(add_residual_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, 0,
                       static_cast<__half*>(output.fp16_ptr()), static_cast<__half*>(residual.fp16_ptr()), n);
}

static void copy_tensor(Tensor& dst, const Tensor& src) {
    HIP_CHECK(hipMemcpy(dst.data, src.data, src.nbytes(), hipMemcpyDeviceToDevice));
}

// --- Model ---

Model::Model(ModelConfig config, ModelWeights weights, MemoryManager& mem)
    : config_(config), weights_(std::move(weights)), mem_(mem)
{
    init_rope_inv_freq();
    printf("  Model: %d layers, hidden=%d, heads=%dQ/%dKV, head_dim=%d\n",
           config_.num_hidden_layers, config_.hidden_size,
           config_.num_attention_heads, config_.num_key_value_heads, config_.head_dim);
    if (config_.is_quantized)
        printf("  GPTQ INT%d, group_size=%d\n", config_.quant_bits, config_.quant_group_size);
}

void Model::init_rope_inv_freq() {
    int half_dim = config_.head_dim / 2;
    std::vector<float> inv_freq_host(half_dim);
    for (int i = 0; i < half_dim; i++)
        inv_freq_host[i] = 1.0f / std::pow(config_.rope_theta, 2.0f * i / config_.head_dim);

    inv_freq_ = mem_.allocate({half_dim}, DType::FP32);
    copy_to_device(inv_freq_, inv_freq_host.data(), half_dim * sizeof(float));
}

void Model::reset_caches(int max_seq_len) {
    kv_caches_.clear();
    for (int i = 0; i < config_.num_hidden_layers; i++) {
        kv_caches_.push_back(std::make_unique<NativeKVCache>(
            config_.num_key_value_heads, max_seq_len, config_.head_dim, mem_));
    }

    max_batch_tokens_ = max_seq_len;
    int hs = config_.hidden_size;
    int hdim = config_.head_dim;
    int n_heads = config_.num_attention_heads;
    int n_kv = config_.num_key_value_heads;
    int inter = config_.intermediate_size;
    int vocab = config_.vocab_size;

    hidden_   = mem_.allocate({max_batch_tokens_, hs}, DType::FP16);
    residual_ = mem_.allocate({max_batch_tokens_, hs}, DType::FP16);
    norm_out_ = mem_.allocate({max_batch_tokens_, hs}, DType::FP16);

    q_buf_     = mem_.allocate({max_batch_tokens_, n_heads * hdim}, DType::FP16);
    k_buf_     = mem_.allocate({max_batch_tokens_, n_kv * hdim}, DType::FP16);
    v_buf_     = mem_.allocate({max_batch_tokens_, n_kv * hdim}, DType::FP16);
    attn_out_  = mem_.allocate({max_batch_tokens_, n_heads * hdim}, DType::FP16);
    o_proj_out_= mem_.allocate({max_batch_tokens_, hs}, DType::FP16);

    // Position IDs for RoPE (int64_t)
    {
        void* ptr = nullptr;
        HIP_CHECK(hipMalloc(&ptr, max_batch_tokens_ * sizeof(int64_t)));
        pos_ids_ = Tensor(ptr, DType::INT32, {max_batch_tokens_});
    }

    gate_buf_  = mem_.allocate({max_batch_tokens_, inter}, DType::FP16);
    up_buf_    = mem_.allocate({max_batch_tokens_, inter}, DType::FP16);
    down_out_  = mem_.allocate({max_batch_tokens_, hs}, DType::FP16);

    logits_ = mem_.allocate({1, vocab}, DType::FP16);

    // Dequant scratch: sized for largest linear layer (gate_proj: hidden→intermediate)
    if (config_.is_quantized) {
        int max_out = std::max(inter, n_heads * hdim);
        int max_in  = std::max(hs, n_heads * hdim);
        dequant_scratch_ = mem_.allocate({max_out, max_in}, DType::FP16);
    }

    printf("  Scratch buffers: %.1f MB\n", mem_.bytes_allocated() / (1024.0 * 1024.0));
}

int Model::cached_seq_len() const {
    if (kv_caches_.empty()) return 0;
    return kv_caches_[0]->seq_len();
}

// --- Dequant-then-GEMM ---

void Model::linear_dequant(const Tensor& input, const QuantizedLinearWeights& qw, Tensor& output) {
    // Dequantize INT4 → FP16 into scratch buffer
    launch_dequant_int4(
        qw.qweight.i32(), qw.qzeros.i32(),
        static_cast<const __half*>(qw.scales.fp16_ptr()),
        qw.g_idx.i32(),
        static_cast<__half*>(dequant_scratch_.fp16_ptr()),
        qw.in_features, qw.out_features,
        config_.quant_group_size, config_.quant_bits
    );

    // GEMM using dequantized weight
    Tensor weight_view = dequant_scratch_.view({qw.out_features, qw.in_features});
    gemm_.linear(input, weight_view, output);
}

// --- Embedding ---

void Model::embedding_lookup(const Tensor& token_ids, int seq_len, Tensor& output) {
    int hs = config_.hidden_size;
    int threads = 256;
    int dim_blocks = (hs + threads - 1) / threads;

    hipLaunchKernelGGL(embedding_lookup_kernel,
                       dim3(seq_len, dim_blocks), dim3(threads), 0, 0,
                       static_cast<const __half*>(weights_.embed_tokens.fp16_ptr()),
                       token_ids.i32(),
                       static_cast<__half*>(output.fp16_ptr()),
                       hs);
}

// --- Attention ---

void Model::attention_block(int layer_idx, Tensor& hidden, int total_seq_len) {
    auto& lw = weights_.layers[layer_idx];
    auto& cache = *kv_caches_[layer_idx];

    int hs = config_.hidden_size;
    int n_heads = config_.num_attention_heads;
    int n_kv = config_.num_key_value_heads;
    int hdim = config_.head_dim;
    int cached_len = cache.seq_len();
    int new_tokens = total_seq_len - cached_len;

    // LayerNorm → QKV projections
    launch_rmsnorm_f16(hidden.data, lw.input_layernorm.data, norm_out_.data,
                       new_tokens, hs, config_.rms_norm_eps);

    Tensor norm_view = norm_out_.view({new_tokens, hs});
    Tensor q_view = q_buf_.view({new_tokens, n_heads * hdim});
    Tensor k_view = k_buf_.view({new_tokens, n_kv * hdim});
    Tensor v_view = v_buf_.view({new_tokens, n_kv * hdim});

    if (config_.is_quantized) {
        linear_dequant(norm_view, lw.q_proj_q, q_view);
        linear_dequant(norm_view, lw.k_proj_q, k_view);
        linear_dequant(norm_view, lw.v_proj_q, v_view);
    } else if (config_.attention_bias) {
        gemm_.linear_bias(norm_view, lw.q_proj, lw.q_bias, q_view);
        gemm_.linear_bias(norm_view, lw.k_proj, lw.k_bias, k_view);
        gemm_.linear_bias(norm_view, lw.v_proj, lw.v_bias, v_view);
    } else {
        gemm_.linear(norm_view, lw.q_proj, q_view);
        gemm_.linear(norm_view, lw.k_proj, k_view);
        gemm_.linear(norm_view, lw.v_proj, v_view);
    }

    // QK-Norm: per-head RMSNorm on Q and K before RoPE
    if (!lw.q_norm.empty()) {
        // q_view is (new_tokens, n_heads * hdim), treat as (new_tokens * n_heads, hdim)
        launch_rmsnorm_f16(q_view.data, lw.q_norm.data, q_view.data,
                           new_tokens * n_heads, hdim, config_.rms_norm_eps);
        launch_rmsnorm_f16(k_view.data, lw.k_norm.data, k_view.data,
                           new_tokens * n_kv, hdim, config_.rms_norm_eps);
    }

    // RoPE
    {
        std::vector<int64_t> pos_host(new_tokens);
        for (int i = 0; i < new_tokens; i++) pos_host[i] = cached_len + i;
        HIP_CHECK(hipMemcpy(pos_ids_.data, pos_host.data(),
                            new_tokens * sizeof(int64_t), hipMemcpyHostToDevice));
    }

    launch_rope_f16(q_view.data, k_view.data,
                    static_cast<const int64_t*>(pos_ids_.data), inv_freq_.fp32(),
                    new_tokens, n_heads, n_kv, hdim);

    // Transpose (new_tokens, n_kv, hdim) → (n_kv, new_tokens, hdim) for cache
    {
        Tensor k_t = mem_.allocate({n_kv, new_tokens, hdim}, DType::FP16);
        Tensor v_t = mem_.allocate({n_kv, new_tokens, hdim}, DType::FP16);

        for (int h = 0; h < n_kv; h++) {
            for (int t = 0; t < new_tokens; t++) {
                void* dst_k = static_cast<char*>(k_t.data) + (h * new_tokens + t) * hdim * sizeof(__half);
                const void* src_k = static_cast<const char*>(k_view.data) + (t * n_kv + h) * hdim * sizeof(__half);
                HIP_CHECK(hipMemcpy(dst_k, src_k, hdim * sizeof(__half), hipMemcpyDeviceToDevice));

                void* dst_v = static_cast<char*>(v_t.data) + (h * new_tokens + t) * hdim * sizeof(__half);
                const void* src_v = static_cast<const char*>(v_view.data) + (t * n_kv + h) * hdim * sizeof(__half);
                HIP_CHECK(hipMemcpy(dst_v, src_v, hdim * sizeof(__half), hipMemcpyDeviceToDevice));
            }
        }

        cache.append(k_t, v_t);
        mem_.free_tensor(k_t);
        mem_.free_tensor(v_t);
    }

    // Attention
    if (new_tokens == 1) {
        Tensor k_full = cache.get_keys();
        Tensor v_full = cache.get_values();
        Tensor attn_view = attn_out_.view({1, n_heads * hdim});

        launch_flash_decode_f16(q_view.data, k_full.data, v_full.data, attn_view.data,
                                1, n_heads, n_kv, cache.seq_len(), max_batch_tokens_, hdim);
    } else {
        int total_seq = cache.seq_len();
        float scale = 1.0f / std::sqrt(static_cast<float>(hdim));

        Tensor q_t = mem_.allocate({n_heads, new_tokens, hdim}, DType::FP16);
        for (int h = 0; h < n_heads; h++) {
            for (int t = 0; t < new_tokens; t++) {
                void* dst = static_cast<char*>(q_t.data) + (h * new_tokens + t) * hdim * sizeof(__half);
                const void* src = static_cast<const char*>(q_view.data) + (t * n_heads + h) * hdim * sizeof(__half);
                HIP_CHECK(hipMemcpy(dst, src, hdim * sizeof(__half), hipMemcpyDeviceToDevice));
            }
        }

        Tensor k_full = cache.get_keys();
        Tensor v_full = cache.get_values();

        int groups = n_heads / n_kv;
        Tensor k_exp = mem_.allocate({n_heads, total_seq, hdim}, DType::FP16);
        Tensor v_exp = mem_.allocate({n_heads, total_seq, hdim}, DType::FP16);
        for (int h = 0; h < n_heads; h++) {
            int kv_h = h / groups;
            const void* k_src = static_cast<const char*>(k_full.data) + kv_h * max_batch_tokens_ * hdim * sizeof(__half);
            void* k_dst = static_cast<char*>(k_exp.data) + h * total_seq * hdim * sizeof(__half);
            HIP_CHECK(hipMemcpy(k_dst, k_src, total_seq * hdim * sizeof(__half), hipMemcpyDeviceToDevice));

            const void* v_src = static_cast<const char*>(v_full.data) + kv_h * max_batch_tokens_ * hdim * sizeof(__half);
            void* v_dst = static_cast<char*>(v_exp.data) + h * total_seq * hdim * sizeof(__half);
            HIP_CHECK(hipMemcpy(v_dst, v_src, total_seq * hdim * sizeof(__half), hipMemcpyDeviceToDevice));
        }

        Tensor scores = mem_.allocate({n_heads, new_tokens, total_seq}, DType::FP16);
        gemm_.batched_matmul_ABt(q_t, k_exp, scores, scale);

        int threads = std::min(total_seq, 256);
        hipLaunchKernelGGL(causal_softmax_kernel,
                           dim3(n_heads, new_tokens), dim3(threads), 0, 0,
                           static_cast<__half*>(scores.fp16_ptr()), new_tokens, total_seq, 0);

        Tensor attn_heads = mem_.allocate({n_heads, new_tokens, hdim}, DType::FP16);
        gemm_.batched_matmul_AB(scores, v_exp, attn_heads);

        Tensor attn_view = attn_out_.view({new_tokens, n_heads * hdim});
        for (int h = 0; h < n_heads; h++) {
            for (int t = 0; t < new_tokens; t++) {
                const void* src = static_cast<const char*>(attn_heads.data) + (h * new_tokens + t) * hdim * sizeof(__half);
                void* dst = static_cast<char*>(attn_view.data) + (t * n_heads + h) * hdim * sizeof(__half);
                HIP_CHECK(hipMemcpy(dst, src, hdim * sizeof(__half), hipMemcpyDeviceToDevice));
            }
        }

        mem_.free_tensor(q_t);
        mem_.free_tensor(k_exp);
        mem_.free_tensor(v_exp);
        mem_.free_tensor(scores);
        mem_.free_tensor(attn_heads);
    }

    // Output projection + residual
    Tensor attn_view = attn_out_.view({new_tokens, n_heads * hdim});
    Tensor oproj_view = o_proj_out_.view({new_tokens, hs});

    if (config_.is_quantized)
        linear_dequant(attn_view, lw.o_proj_q, oproj_view);
    else
        gemm_.linear(attn_view, lw.o_proj, oproj_view);

    Tensor hidden_view = hidden.view({new_tokens, hs});
    add_residual(hidden_view, oproj_view);
}

// --- MLP ---

void Model::mlp_block(int layer_idx, Tensor& hidden) {
    auto& lw = weights_.layers[layer_idx];
    int hs = config_.hidden_size;
    int inter = config_.intermediate_size;
    int new_tokens = static_cast<int>(hidden.shape[0]);

    launch_rmsnorm_f16(hidden.data, lw.post_attention_layernorm.data, norm_out_.data,
                       new_tokens, hs, config_.rms_norm_eps);

    Tensor norm_view = norm_out_.view({new_tokens, hs});
    Tensor gate_view = gate_buf_.view({new_tokens, inter});
    Tensor up_view   = up_buf_.view({new_tokens, inter});

    if (config_.is_quantized) {
        linear_dequant(norm_view, lw.gate_proj_q, gate_view);
        linear_dequant(norm_view, lw.up_proj_q, up_view);
    } else {
        gemm_.linear(norm_view, lw.gate_proj, gate_view);
        gemm_.linear(norm_view, lw.up_proj, up_view);
    }

    launch_swiglu_f16(gate_view.data, up_view.data, new_tokens * inter);

    Tensor down_view = down_out_.view({new_tokens, hs});
    if (config_.is_quantized)
        linear_dequant(gate_view, lw.down_proj_q, down_view);
    else
        gemm_.linear(gate_view, lw.down_proj, down_view);

    Tensor hidden_view = hidden.view({new_tokens, hs});
    add_residual(hidden_view, down_view);
}

// --- Forward pass ---

Tensor Model::forward(const Tensor& token_ids, int seq_len) {
    int hs = config_.hidden_size;
    Tensor hidden_view = hidden_.view({seq_len, hs});
    embedding_lookup(token_ids, seq_len, hidden_view);

    int total_seq = cached_seq_len() + seq_len;

    for (int layer = 0; layer < config_.num_hidden_layers; layer++) {
        Tensor res_view = residual_.view({seq_len, hs});
        copy_tensor(res_view, hidden_view);
        attention_block(layer, hidden_view, total_seq);
        mlp_block(layer, hidden_view);
    }

    // Final norm + LM head (last token only)
    Tensor final_norm_out = norm_out_.view({seq_len, hs});
    launch_rmsnorm_f16(hidden_view.data, weights_.final_norm.data, final_norm_out.data,
                       seq_len, hs, config_.rms_norm_eps);

    Tensor last_hidden = Tensor(
        static_cast<char*>(final_norm_out.data) + (seq_len - 1) * hs * sizeof(__half),
        DType::FP16, {1, hs}
    );
    gemm_.linear(last_hidden, weights_.lm_head, logits_);

    return logits_;
}
