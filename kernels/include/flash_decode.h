#pragma once

void launch_flash_decode_f16(const void* q, const void* k, const void* v, void* out, 
                             int batch, int num_heads, int num_kv_heads, int seq_len, int max_seq_len, int head_dim);
