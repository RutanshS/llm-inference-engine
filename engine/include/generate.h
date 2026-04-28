#pragma once

#include "model.h"
#include <string>
#include <vector>
#include <functional>

struct SamplingConfig {
    float temperature = 0.6f;
    int top_k = 50;
    float top_p = 0.9f;
    bool greedy = true;
    int max_new_tokens = 50;
};

struct GenerationStats {
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    double total_time_ms = 0.0;
    int tokens_generated = 0;
    double tokens_per_second = 0.0;
};

std::vector<int> generate(
    Model& model,
    const std::vector<int>& prompt_ids,
    int eos_token_id,
    const SamplingConfig& config,
    GenerationStats& stats,
    std::function<void(int)> on_token = nullptr
);
