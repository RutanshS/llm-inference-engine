"""Qwen2/Qwen3 model configuration."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class QuantConfig:
    bits: int = 4
    group_size: int = 128
    sym: bool = True
    desc_act: bool = False


@dataclass
class Qwen2Config:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 131072
    tie_word_embeddings: bool = False
    attention_dropout: float = 0.0
    torch_dtype: str = "bfloat16"
    attention_bias: bool = True
    head_dim: Optional[int] = None
    model_type: str = "qwen2"
    quant_config: Optional[QuantConfig] = None

    @property
    def computed_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def is_quantized(self) -> bool:
        return self.quant_config is not None

    @property
    def is_qwen3(self) -> bool:
        return self.model_type == "qwen3"

    @classmethod
    def from_json(cls, path: str | Path) -> "Qwen2Config":
        with open(path, "r") as f:
            data = json.load(f)

        quant_config = None
        qc = data.get("quantization_config")
        if qc and qc.get("quant_method") == "gptq":
            quant_config = QuantConfig(
                bits=qc.get("bits", 4),
                group_size=qc.get("group_size", 128),
                sym=qc.get("sym", True),
                desc_act=qc.get("desc_act", False),
            )

        return cls(
            hidden_size=data.get("hidden_size", cls.hidden_size),
            intermediate_size=data.get("intermediate_size", cls.intermediate_size),
            num_hidden_layers=data.get("num_hidden_layers", cls.num_hidden_layers),
            num_attention_heads=data.get("num_attention_heads", cls.num_attention_heads),
            num_key_value_heads=data.get("num_key_value_heads", cls.num_key_value_heads),
            vocab_size=data.get("vocab_size", cls.vocab_size),
            rms_norm_eps=data.get("rms_norm_eps", cls.rms_norm_eps),
            rope_theta=data.get("rope_theta", cls.rope_theta),
            max_position_embeddings=data.get("max_position_embeddings", cls.max_position_embeddings),
            tie_word_embeddings=data.get("tie_word_embeddings", cls.tie_word_embeddings),
            attention_dropout=data.get("attention_dropout", cls.attention_dropout),
            torch_dtype=data.get("torch_dtype", cls.torch_dtype),
            attention_bias=data.get("attention_bias", True),
            head_dim=data.get("head_dim"),
            model_type=data.get("model_type", "qwen2"),
            quant_config=quant_config,
        )
