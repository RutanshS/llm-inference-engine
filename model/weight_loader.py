"""Weight loader — supports FP16 safetensors and GPTQ INT4 sharded safetensors."""

import json
import logging
from pathlib import Path
from typing import Optional

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from .config import Qwen2Config
from .transformer import Transformer

logger = logging.getLogger(__name__)

QWEN2_MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
QWEN3_GPTQ_MODEL_ID = "JunHowie/Qwen3-8B-GPTQ-Int4"


def _map_hf_key(hf_key: str) -> str:
    if hf_key.startswith("model."):
        key = hf_key[len("model."):]
    else:
        key = hf_key
    key = key.replace("self_attn", "attention")
    return key


def download_model(model_id: str, cache_dir: Optional[str] = None) -> Path:
    logger.info(f"Downloading {model_id}...")
    model_dir = snapshot_download(
        model_id,
        cache_dir=cache_dir,
        allow_patterns=[
            "config.json", "quantize_config.json",
            "model.safetensors", "model*.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "generation_config.json",
        ],
    )
    logger.info(f"Downloaded to: {model_dir}")
    return Path(model_dir)


def load_config(model_dir: Path) -> Qwen2Config:
    return Qwen2Config.from_json(model_dir / "config.json")


def _load_sharded_safetensors(model_dir: Path, device: str = "cpu") -> dict:
    """Load weights from potentially sharded safetensors files."""
    index_path = model_dir / "model.safetensors.index.json"

    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)
        shard_files = set(index["weight_map"].values())
        all_weights = {}
        for shard_file in sorted(shard_files):
            shard_path = model_dir / shard_file
            logger.info(f"Loading shard: {shard_file}")
            shard_weights = load_file(str(shard_path), device=device)
            all_weights.update(shard_weights)
        return all_weights
    else:
        single_path = model_dir / "model.safetensors"
        if single_path.exists():
            return load_file(str(single_path), device=device)
        raise FileNotFoundError(f"No safetensors found in {model_dir}")


def load_weights(model, model_dir, device="cpu", dtype=torch.float16):
    """Load either FP16 or GPTQ weights into model. Streams CPU→GPU per-tensor."""
    config = model.config

    # Move empty model scaffold to GPU first (zero-init'd buffers, cheap)
    model = model.to(device=device)

    # Load safetensors to CPU to avoid doubling VRAM usage
    hf_weights = _load_sharded_safetensors(model_dir, device="cpu")
    our_params = {}

    for name, param in model.named_parameters():
        our_params[name] = param
    for name, buf in model.named_buffers():
        our_params[name] = buf

    loaded_keys = set()
    skipped_keys = []

    for hf_key, tensor in hf_weights.items():
        our_key = _map_hf_key(hf_key)

        if our_key not in our_params:
            skipped_keys.append(f"{hf_key} -> {our_key}")
            continue

        target = our_params[our_key]
        if tensor.shape != target.shape:
            raise ValueError(f"Shape mismatch: {our_key}: HF={tensor.shape}, ours={target.shape}")

        with torch.no_grad():
            if target.dtype in (torch.int32, torch.int64):
                target.data.copy_(tensor.to(dtype=target.dtype))
            elif target.dtype == torch.float16:
                target.data.copy_(tensor.to(dtype=torch.float16))
            else:
                target.data.copy_(tensor.to(dtype=dtype))

        loaded_keys.add(our_key)

    del hf_weights

    missing = set(our_params.keys()) - loaded_keys
    missing = {k for k in missing if "inv_freq" not in k}
    if missing:
        logger.warning(f"Missing keys ({len(missing)}): {sorted(missing)[:10]}...")
    if skipped_keys:
        logger.debug(f"Skipped {len(skipped_keys)} HF keys")

    logger.info(f"Loaded {len(loaded_keys)}/{len(our_params)} parameters")
    return model


def load_model(model_id=None, device="cuda", dtype=torch.float16, cache_dir=None):
    if model_id is None:
        model_id = QWEN2_MODEL_ID

    model_dir = download_model(model_id, cache_dir)
    config = load_config(model_dir)

    model_type = "Qwen3 GPTQ-INT4" if config.is_quantized else "Qwen2 FP16"
    logger.info(f"Model: {model_type} | {config.num_hidden_layers}L, {config.hidden_size}H, "
                f"{config.num_attention_heads}Q/{config.num_key_value_heads}KV")

    model = Transformer(config)
    model = load_weights(model, model_dir, device=device, dtype=dtype)
    model.eval()
    return model, config, model_dir
