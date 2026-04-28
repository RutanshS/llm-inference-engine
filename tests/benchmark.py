"""Quick benchmark — baseline vs custom HIP kernel modes."""

import os
import sys
import time
import torch

# Add the project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.transformer import Transformer
from transformers import AutoTokenizer
from model.generate import generate

def run_benchmark_mode(mode_name: str, prompt: str, max_tokens: int = 50):
    print(f"\n{'='*60}")
    print(f"Executing Mode: {mode_name.upper()}")
    print(f"{'='*60}")
    
    os.environ["ENGINE_MODE"] = mode_name
    
    # Flush GPU memory before each run
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    from model.weight_loader import load_model
    model, _, _ = load_model(device=torch.device("cuda"), dtype=torch.bfloat16)
    
    # Dummy warmup run to compile kernels
    _ = generate(model, tokenizer, "Warmup.", max_new_tokens=2, device="cuda")
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_vram = torch.cuda.memory_allocated()
    
    print(f"\nPrompt: {prompt}")
    print("Generating...")
    
    # True Generation Run
    out = generate(
        model, 
        tokenizer, 
        prompt, 
        max_new_tokens=max_tokens, 
        temperature=0.7,
        device="cuda"
    )
    
    peak_vram = torch.cuda.max_memory_allocated()
    
    print(f"\n--- Output Text ---")
    print(out['text'])
    print(f"-------------------")
    
    result = {
        "mode": mode_name,
        "tokens_sec": out['tokens_per_second'],
        "ttft": out['ttft'] * 1000,
        "tpot": out['tpot'] * 1000,
        "peak_vram_gb": peak_vram / (1024**3),
        "text": out['text'].replace('\n', ' ')
    }
    
    # Cleanup memory heavy variables for next run
    del model
    del tokenizer
    torch.cuda.empty_cache()
    
    return result

if __name__ == "__main__":
    # Generate 50 tokens to accurately compare TTFT vs TPOT metrics over equal lengths
    prompt = "Explain the architecture of a GPU."
    modes = ["baseline", "custom_native_kv"]
    
    results = []
    for mode in modes:
        res = run_benchmark_mode(mode, prompt, max_tokens=50)
        results.append(res)
        
    print("\n\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    print(f"{'Mode':<18} | {'TTFT (ms)':<10} | {'TPOT (ms)':<10} | {'Tok/Sec':<8} | {'VRAM (GB)':<10}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['mode']:<18} | {r['ttft']:<10.1f} | {r['tpot']:<10.2f} | {r['tokens_sec']:<8.2f} | {r['peak_vram_gb']:<10.3f}")
