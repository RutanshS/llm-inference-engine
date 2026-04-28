"""GQA with optional QK-Norm (Qwen3) and GPTQ quantized projections."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen2Config
from .layers import RMSNorm, QuantLinear, apply_rotary_pos_emb


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class Attention(nn.Module):

    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.computed_head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_key_value_groups
        self.scaling = self.head_dim ** -0.5
        self.use_qk_norm = config.is_qwen3

        if config.is_quantized:
            qc = config.quant_config
            self.q_proj = QuantLinear(config.hidden_size, self.num_heads * self.head_dim, qc.bits, qc.group_size)
            self.k_proj = QuantLinear(config.hidden_size, self.num_kv_heads * self.head_dim, qc.bits, qc.group_size)
            self.v_proj = QuantLinear(config.hidden_size, self.num_kv_heads * self.head_dim, qc.bits, qc.group_size)
            self.o_proj = QuantLinear(self.num_heads * self.head_dim, config.hidden_size, qc.bits, qc.group_size)
        else:
            use_bias = config.attention_bias
            self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=use_bias)
            self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=use_bias)
            self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=use_bias)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        # QK-Norm: Qwen3 applies RMSNorm to Q and K per-head before RoPE
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, hidden_states, position_ids, cos=None, sin=None, attention_mask=None, layer_past=None):
        batch_size, seq_len, _ = hidden_states.shape

        query_states = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # QK-Norm (Qwen3): normalize Q,K per-head before RoPE
        if self.use_qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        # RoPE
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # KV cache
        if layer_past is not None:
            layer_past.append(key_states, value_states)
            key_states, value_states = layer_past.fetch_all(dtype=query_states.dtype)

        # Attention
        key_states = repeat_kv(key_states, self.num_kv_groups)
        value_states = repeat_kv(value_states, self.num_kv_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).contiguous().reshape(batch_size, seq_len, -1)
        return self.o_proj(attn_output)
