#include "generate.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>
#include <cstdio>

#define HIP_CHECK(call) do {                                              \
    hipError_t err = (call);                                              \
    if (err != hipSuccess) {                                              \
        fprintf(stderr, "HIP error at %s:%d: %s\n",                      \
                __FILE__, __LINE__, hipGetErrorString(err));              \
        throw std::runtime_error(hipGetErrorString(err));                 \
    }                                                                     \
} while(0)

// FP16 → float on host (bit manipulation)
static inline float fp16_to_float(uint16_t bits) {
    uint32_t sign = (bits >> 15) & 0x1;
    uint32_t exp  = (bits >> 10) & 0x1F;
    uint32_t man  = bits & 0x3FF;
    float val;
    if (exp == 0) val = std::ldexp(static_cast<float>(man), -24);
    else if (exp == 0x1F) val = (man == 0) ? INFINITY : NAN;
    else val = std::ldexp(static_cast<float>(1024 + man), static_cast<int>(exp) - 25);
    return sign ? -val : val;
}

static int sample_greedy(const std::vector<float>& logits) {
    return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

static int sample_topk_topp(
    std::vector<float>& logits, float temperature, int top_k, float top_p,
    std::mt19937& rng
) {
    int vocab_size = static_cast<int>(logits.size());

    if (temperature > 0.0f) {
        float inv_temp = 1.0f / temperature;
        for (auto& l : logits) l *= inv_temp;
    }

    float max_val = *std::max_element(logits.begin(), logits.end());
    float sum = 0.0f;
    for (auto& l : logits) { l = std::exp(l - max_val); sum += l; }
    for (auto& l : logits) l /= sum;

    std::vector<int> indices(vocab_size);
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(indices.begin(), indices.begin() + std::min(top_k, vocab_size),
                      indices.end(), [&](int a, int b) { return logits[a] > logits[b]; });

    int n = std::min(top_k, vocab_size);
    float cumsum = 0.0f;
    int cutoff = n;
    for (int i = 0; i < n; i++) {
        cumsum += logits[indices[i]];
        if (cumsum >= top_p) { cutoff = i + 1; break; }
    }

    float kept_sum = 0.0f;
    for (int i = 0; i < cutoff; i++) kept_sum += logits[indices[i]];

    std::uniform_real_distribution<float> dist(0.0f, kept_sum);
    float r = dist(rng), running = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        running += logits[indices[i]];
        if (running >= r) return indices[i];
    }
    return indices[0];
}

// Decode logits from GPU, convert FP16 → FP32, sample next token
static int decode_and_sample(
    const Tensor& logits, int vocab_size, const SamplingConfig& config,
    std::mt19937& rng
) {
    std::vector<uint16_t> fp16_buf(vocab_size);
    HIP_CHECK(hipMemcpy(fp16_buf.data(), logits.data, vocab_size * sizeof(uint16_t),
                        hipMemcpyDeviceToHost));

    std::vector<float> logits_f32(vocab_size);
    for (int i = 0; i < vocab_size; i++)
        logits_f32[i] = fp16_to_float(fp16_buf[i]);

    if (config.greedy)
        return sample_greedy(logits_f32);
    return sample_topk_topp(logits_f32, config.temperature, config.top_k, config.top_p, rng);
}

std::vector<int> generate(
    Model& model,
    const std::vector<int>& prompt_ids,
    int eos_token_id,
    const SamplingConfig& config,
    GenerationStats& stats,
    std::function<void(int)> on_token
) {
    int vocab_size = model.config().vocab_size;
    int prompt_len = static_cast<int>(prompt_ids.size());
    int max_total = prompt_len + config.max_new_tokens;

    model.reset_caches(max_total);

    std::vector<int> all_tokens(prompt_ids.begin(), prompt_ids.end());
    std::mt19937 rng(42);

    auto t_start = std::chrono::high_resolution_clock::now();

    // --- Prefill ---
    {
        void* ptr = nullptr;
        HIP_CHECK(hipMalloc(&ptr, prompt_len * sizeof(int32_t)));
        Tensor input_ids(ptr, DType::INT32, {prompt_len});

        std::vector<int32_t> ids32(prompt_ids.begin(), prompt_ids.end());
        HIP_CHECK(hipMemcpy(ptr, ids32.data(), prompt_len * sizeof(int32_t), hipMemcpyHostToDevice));

        Tensor logits = model.forward(input_ids, prompt_len);
        HIP_CHECK(hipDeviceSynchronize());

        auto t_prefill = std::chrono::high_resolution_clock::now();
        stats.ttft_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();

        int next = decode_and_sample(logits, vocab_size, config, rng);
        all_tokens.push_back(next);
        stats.tokens_generated++;
        if (on_token) on_token(next);

        HIP_CHECK(hipFree(ptr));
    }

    // --- Decode loop ---
    auto t_decode_start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < config.max_new_tokens - 1; step++) {
        int last_token = all_tokens.back();
        if (last_token == eos_token_id) break;

        void* ptr = nullptr;
        HIP_CHECK(hipMalloc(&ptr, sizeof(int32_t)));
        Tensor input_id(ptr, DType::INT32, {1});
        int32_t tok32 = static_cast<int32_t>(last_token);
        HIP_CHECK(hipMemcpy(ptr, &tok32, sizeof(int32_t), hipMemcpyHostToDevice));

        Tensor logits = model.forward(input_id, 1);
        HIP_CHECK(hipDeviceSynchronize());

        int next = decode_and_sample(logits, vocab_size, config, rng);
        all_tokens.push_back(next);
        stats.tokens_generated++;
        if (on_token) on_token(next);

        HIP_CHECK(hipFree(ptr));
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_decode_start).count();

    stats.total_time_ms = total_ms;
    if (stats.tokens_generated > 1)
        stats.tpot_ms = decode_ms / (stats.tokens_generated - 1);
    stats.tokens_per_second = stats.tokens_generated / (total_ms / 1000.0);

    return all_tokens;
}
