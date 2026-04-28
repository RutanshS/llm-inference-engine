"""Benchmark suite — PyTorch baseline vs custom HIP kernels.

Usage: python tests/benchmark_suite.py
"""

import os
import sys
import time
import json
import math
from datetime import datetime

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.transformer import Transformer
from model.weight_loader import load_model, MODEL_ID
from model.generate import generate
from model.kv_cache import NativeKVCache
from transformers import AutoTokenizer

BENCHMARK_PROMPTS = {
    "factual_short": "What is photosynthesis?",
    "reasoning": "Explain step by step how a computer processor executes an instruction.",
    "creative": "Write a short poem about the ocean at night.",
}

TOKEN_LENGTHS = [30, 50]
ENGINE_MODES = ["baseline", "custom_native_kv"]

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
WARMUP_TOKENS = 3


@torch.no_grad()
def generate_with_per_token_timing(model, tokenizer, prompt, max_new_tokens=50, device="cuda"):
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    eos_token_id = tokenizer.eos_token_id

    batch_size = input_ids.shape[0]
    total_max_seq = input_ids.shape[1] + max_new_tokens

    past_key_values = [
        NativeKVCache(batch_size, total_max_seq, model.config.num_key_value_heads, model.config.head_dim, device=device)
        for _ in range(model.config.num_hidden_layers)
    ]

    current_input_ids = input_ids
    token_times = []
    generated_tokens = 0
    start_time = time.perf_counter()
    ttft = 0.0
    decode_start_time = 0.0

    for step in range(max_new_tokens):
        step_start = time.perf_counter()
        logits = model(current_input_ids, past_key_values=past_key_values)
        torch.cuda.synchronize()
        step_end = time.perf_counter()

        if step == 0:
            ttft = step_end - start_time
            decode_start_time = time.perf_counter()
        else:
            token_times.append(step_end - step_start)

        next_token_logits = logits[:, -1, :]
        next_token_id = torch.argmax(next_token_logits, dim=-1)

        input_ids = torch.cat([input_ids, next_token_id.unsqueeze(0)], dim=1)
        generated_tokens += 1
        current_input_ids = next_token_id.unsqueeze(0)

        if next_token_id.item() == eos_token_id:
            break

    end_time = time.perf_counter()
    total_time = end_time - start_time
    decode_time = end_time - decode_start_time
    full_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)

    if len(token_times) > 0:
        sorted_times = sorted(token_times)
        n = len(sorted_times)
        p50 = sorted_times[int(n * 0.50)] * 1000
        p90 = sorted_times[int(min(n * 0.90, n - 1))] * 1000
        p99 = sorted_times[int(min(n * 0.99, n - 1))] * 1000
        mean_tpot = sum(token_times) / len(token_times) * 1000
    else:
        p50 = p90 = p99 = mean_tpot = 0.0

    return {
        "text": full_text,
        "prompt": prompt,
        "tokens_generated": generated_tokens,
        "total_time": total_time,
        "ttft": ttft,
        "tpot": (decode_time / (generated_tokens - 1)) if generated_tokens > 1 else decode_time,
        "decode_time": decode_time,
        "tokens_per_second": generated_tokens / total_time if total_time > 0 else 0,
        "p50_ms": p50,
        "p90_ms": p90,
        "p99_ms": p99,
        "mean_tpot_ms": mean_tpot,
    }


def estimate_kv_cache_bytes(num_layers, num_kv_heads, head_dim, seq_len, batch_size=1):
    """BF16: 2 bytes/element, head_dim elements, K+V."""
    per_token = head_dim * 2 * 2  # head_dim × bf16 × (K + V)
    return batch_size * num_kv_heads * seq_len * per_token * num_layers


def run_single_benchmark(model, tokenizer, mode, prompt, prompt_name, max_tokens):
    os.environ["ENGINE_MODE"] = mode
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    _ = generate_with_per_token_timing(model, tokenizer, "Hi", max_new_tokens=WARMUP_TOKENS, device=DEVICE)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model_vram = torch.cuda.memory_allocated()

    result = generate_with_per_token_timing(model, tokenizer, prompt, max_new_tokens=max_tokens, device=DEVICE)
    torch.cuda.synchronize()

    peak_vram = torch.cuda.max_memory_allocated()

    kv_bytes = estimate_kv_cache_bytes(
        model.config.num_hidden_layers, model.config.num_key_value_heads,
        model.config.head_dim,
        result["tokens_generated"] + len(tokenizer.encode(prompt)),
    )

    return {
        "mode": mode,
        "prompt_name": prompt_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "tokens_generated": result["tokens_generated"],
        "ttft_ms": result["ttft"] * 1000,
        "tpot_ms": result["tpot"] * 1000,
        "mean_tpot_ms": result["mean_tpot_ms"],
        "p50_ms": result["p50_ms"],
        "p90_ms": result["p90_ms"],
        "p99_ms": result["p99_ms"],
        "tokens_per_sec": result["tokens_per_second"],
        "total_time_s": result["total_time"],
        "model_vram_gb": model_vram / (1024**3),
        "peak_vram_gb": peak_vram / (1024**3),
        "kv_cache_est_mb": kv_bytes / (1024**2),
        "output_text": result["text"],
    }


def main():
    print("=" * 90)
    print("LLM INFERENCE ENGINE — BENCHMARK SUITE")
    print("=" * 90)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Model: {MODEL_ID}")
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0)})")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Dtype: {DTYPE}")
    print(f"Modes: {ENGINE_MODES}")
    print("=" * 90)

    print("\nLoading model...")
    model, config, model_dir = load_model(device=DEVICE, dtype=DTYPE)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model_vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"Model loaded. VRAM: {model_vram_gb:.2f} GB")

    all_results = []

    print("\n" + "=" * 90)
    print("PERFORMANCE BENCHMARKS")
    print("=" * 90)

    for mode in ENGINE_MODES:
        for prompt_name, prompt in BENCHMARK_PROMPTS.items():
            for max_tokens in TOKEN_LENGTHS:
                label = f"[{mode}] {prompt_name} @ {max_tokens}tok"
                print(f"\n>>> {label}")
                try:
                    result = run_single_benchmark(model, tokenizer, mode, prompt, prompt_name, max_tokens)
                    all_results.append(result)
                    print(f"    TTFT: {result['ttft_ms']:.1f}ms | TPOT: {result['tpot_ms']:.2f}ms | "
                          f"Tok/s: {result['tokens_per_sec']:.1f} | Peak: {result['peak_vram_gb']:.2f}GB")
                    text_preview = result['output_text'][:120].replace('\n', ' ')
                    print(f"    Output: {text_preview}...")
                except Exception as e:
                    print(f"    FAILED: {e}")
                    all_results.append({"mode": mode, "prompt_name": prompt_name, "max_tokens": max_tokens, "error": str(e)})

    # Summary table
    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)

    header = f"{'Mode':<20} | {'Prompt':<18} | {'Tok':<4} | {'TTFT(ms)':<9} | {'TPOT(ms)':<9} | {'P50(ms)':<8} | {'P90(ms)':<8} | {'Tok/s':<7} | {'Peak(GB)':<9}"
    print(header)
    print("-" * len(header))

    for r in all_results:
        if "error" in r:
            print(f"{r['mode']:<20} | {r['prompt_name']:<18} | {r['max_tokens']:<4} | {'ERROR':<9}")
            continue
        print(f"{r['mode']:<20} | {r['prompt_name']:<18} | {r['tokens_generated']:<4} | "
              f"{r['ttft_ms']:<9.1f} | {r['tpot_ms']:<9.2f} | {r['p50_ms']:<8.1f} | "
              f"{r['p90_ms']:<8.1f} | {r['tokens_per_sec']:<7.1f} | {r['peak_vram_gb']:<9.2f}")

    output_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    output = {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL_ID,
        "device": torch.cuda.get_device_name(0),
        "dtype": str(DTYPE),
        "model_vram_gb": model_vram_gb,
        "benchmarks": all_results,
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n✅ Results saved to {output_path}")

    del model, tokenizer
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
