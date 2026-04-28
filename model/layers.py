"""Primitive layers: RMSNorm, RoPE, SwiGLU MLP, GPTQ Linear."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen2Config


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight.to(input_dtype) * x.to(input_dtype)


class QuantLinear(nn.Module):
    """GPTQ INT4 linear layer — dequantizes packed int32 weights on the fly."""

    def __init__(self, in_features, out_features, bits=4, group_size=128):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.pack_factor = 32 // bits  # 8 for int4

        # GPTQ packs along in_features: qweight is (in_features/8, out_features)
        self.register_buffer("qweight", torch.zeros(in_features // self.pack_factor, out_features, dtype=torch.int32))
        self.register_buffer("qzeros", torch.zeros(in_features // group_size, out_features // self.pack_factor, dtype=torch.int32))
        self.register_buffer("scales", torch.zeros(in_features // group_size, out_features, dtype=torch.float16))
        self.register_buffer("g_idx", torch.arange(in_features, dtype=torch.int32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._dequantize()
        return F.linear(x.to(weight.dtype), weight)

    def _dequantize(self) -> torch.Tensor:
        """Unpack INT4 → FP16 weight matrix (out_features, in_features)."""
        # Unpack all 8 input rows from each packed int32 in qweight
        shifts = torch.arange(0, 32, self.bits, device=self.qweight.device, dtype=torch.int32)
        mask = (1 << self.bits) - 1

        # (in_features/8, out_features, 8) -> reshape to (in_features, out_features)
        w_unpacked = ((self.qweight.unsqueeze(-1) >> shifts) & mask)
        w_unpacked = w_unpacked.permute(0, 2, 1).reshape(self.in_features, self.out_features)

        # Unpack qzeros: (groups, out_features/8) -> (groups, out_features)
        z_unpacked = ((self.qzeros.unsqueeze(-1) >> shifts) & mask)
        z_unpacked = z_unpacked.permute(0, 2, 1).reshape(-1, self.out_features)

        # g_idx: input row → group index
        z = z_unpacked[self.g_idx.long(), :]  # (in_features, out_features)
        s = self.scales[self.g_idx.long(), :]  # (in_features, out_features)

        # GPTQ stores qzeros with -1 offset; correct formula is (w - (z + 1)) * scale
        weight = (w_unpacked.float() - (z.float() + 1.0)) * s.float()

        return weight.T.to(torch.float16)  # (out_features, in_features)


class RotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen2Config, device: torch.device | None = None):
        super().__init__()
        self.dim = config.computed_head_dim
        self.max_seq_len = config.max_position_embeddings
        self.base = config.rope_theta

        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(
            position_ids.shape[0], -1, 1
        ).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class MLP(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()
        if config.is_quantized:
            qc = config.quant_config
            self.gate_proj = QuantLinear(config.hidden_size, config.intermediate_size, qc.bits, qc.group_size)
            self.up_proj = QuantLinear(config.hidden_size, config.intermediate_size, qc.bits, qc.group_size)
            self.down_proj = QuantLinear(config.intermediate_size, config.hidden_size, qc.bits, qc.group_size)
        else:
            self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
            self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
            self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
