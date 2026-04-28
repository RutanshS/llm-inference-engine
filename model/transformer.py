"""Qwen2/Qwen3 decoder-only transformer."""

import torch
import torch.nn as nn

from .config import Qwen2Config
from .layers import RMSNorm, RotaryEmbedding, MLP
from .attention import Attention


class TransformerBlock(nn.Module):
    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention = Attention(config, layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(self, hidden_states, position_ids, cos=None, sin=None, attention_mask=None, layer_past=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.attention(hidden_states, position_ids, cos, sin, attention_mask, layer_past=layer_past)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Transformer(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.rotary_emb = RotaryEmbedding(config)

    def forward(self, input_ids, position_ids=None, past_key_values=None):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        past_len = past_key_values[0].seq_len if past_key_values is not None else 0
        total_len = past_len + seq_len

        if position_ids is None:
            position_ids = torch.arange(past_len, total_len, device=device).unsqueeze(0).expand(batch_size, -1)

        hidden_states = self.embed_tokens(input_ids).to(torch.float16)
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        attention_mask = self._build_causal_mask(seq_len, past_len, device, hidden_states.dtype)

        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            hidden_states = layer(hidden_states, position_ids, cos, sin, attention_mask, layer_past=layer_past)

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states.to(self.lm_head.weight.dtype))
        return logits

    def _build_causal_mask(self, seq_len, past_len, device, dtype):
        if seq_len == 1:
            return None
        total_len = past_len + seq_len
        mask = torch.full((seq_len, total_len), float("-inf"), device=device, dtype=dtype)
        mask = torch.triu(mask, diagonal=past_len + 1)
        return mask.unsqueeze(0).unsqueeze(0)
