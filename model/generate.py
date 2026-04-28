"""Autoregressive token generation with KV caching and top-k/top-p sampling."""

import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from .transformer import Transformer
from .kv_cache import NativeKVCache


@torch.no_grad()
def generate(
    model: Transformer,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    device: torch.device | str = "cuda",
) -> dict:
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    eos_token_id = tokenizer.eos_token_id

    generated_tokens = 0
    start_time = time.perf_counter()

    batch_size = input_ids.shape[0]
    total_max_seq = input_ids.shape[1] + max_new_tokens

    past_key_values = [
        NativeKVCache(batch_size, total_max_seq, model.config.num_key_value_heads, model.config.computed_head_dim, device=device)
        for _ in range(model.config.num_hidden_layers)
    ]

    current_input_ids = input_ids
    ttft = 0.0
    decode_start_time = 0.0

    for step in range(max_new_tokens):
        logits = model(current_input_ids, past_key_values=past_key_values)

        if step == 0:
            ttft = time.perf_counter() - start_time
            decode_start_time = time.perf_counter()

        next_token_logits = logits[:, -1, :]
        next_token_id = _sample_token(next_token_logits, temperature, top_k, top_p)

        input_ids = torch.cat([input_ids, next_token_id.unsqueeze(0)], dim=1)
        generated_tokens += 1
        current_input_ids = next_token_id.unsqueeze(0)

        token_str = tokenizer.decode(next_token_id, skip_special_tokens=True)
        print(token_str, end="", flush=True)

        if next_token_id.item() == eos_token_id:
            break

    end_time = time.perf_counter()
    total_time = end_time - start_time
    decode_time = end_time - decode_start_time

    full_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    print()

    return {
        "text": full_text,
        "prompt": prompt,
        "tokens_generated": generated_tokens,
        "total_time": total_time,
        "ttft": ttft,
        "tpot": (decode_time / (generated_tokens - 1)) if generated_tokens > 1 else decode_time,
        "decode_time": decode_time,
        "tokens_per_second": generated_tokens / total_time if total_time > 0 else 0,
    }


def _sample_token(logits, temperature=0.7, top_k=50, top_p=0.9):
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1)

    logits = logits / temperature

    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        top_k_values, _ = torch.topk(logits, top_k, dim=-1)
        threshold = top_k_values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits[sorted_mask] = float("-inf")
        logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return next_token
