"""FP16 KV cache — pre-allocated, append-only, no runtime alloc."""

import torch


class NativeKVCache:
    def __init__(self, batch_size, max_seq_len, num_kv_heads, head_dim, device="cuda"):
        self.max_seq_len = max_seq_len
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.k_cache_raw = torch.empty((batch_size, num_kv_heads, max_seq_len, head_dim), dtype=torch.float16, device=device)
        self.v_cache_raw = torch.empty((batch_size, num_kv_heads, max_seq_len, head_dim), dtype=torch.float16, device=device)
        self.seq_len = 0

    def append(self, k_states: torch.Tensor, v_states: torch.Tensor):
        bsz, heads, chunk_len, _ = k_states.shape
        start = self.seq_len
        end = start + chunk_len

        self.k_cache_raw[:, :, start:end, :] = k_states
        self.v_cache_raw[:, :, start:end, :] = v_states
        self.seq_len = end

    def fetch_all(self, dtype):
        k_full = self.k_cache_raw[:, :, :self.seq_len, :].to(dtype)
        v_full = self.v_cache_raw[:, :, :self.seq_len, :].to(dtype)
        return k_full, v_full
