#pragma once

#include <cstdint>
void launch_rope_f16(void* q, void* k, const int64_t* pos, const float* inv_freq, int batch_seq_tokens, int num_q_heads, int num_kv_heads, int head_dim);
