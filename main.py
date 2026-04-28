"""Entry point — run Qwen2 (1.5B FP16) or Qwen3 (8B GPTQ-INT4)."""

import os
import sys
import argparse
import logging
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))

from model.weight_loader import load_model, QWEN2_MODEL_ID, QWEN3_GPTQ_MODEL_ID
from model.generate import generate

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen2-1.5b", "qwen3-8b"], default="qwen3-8b")
    parser.add_argument("--prompt", default="What is the capital of France?")
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    model_id = QWEN3_GPTQ_MODEL_ID if args.model == "qwen3-8b" else QWEN2_MODEL_ID
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading {args.model}...")
    model, config, model_dir = load_model(model_id=model_id, device=device)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    print(f"Loaded. VRAM: {vram_gb:.2f} GB | Quantized: {config.is_quantized}")
    print(f"Config: {config.num_hidden_layers}L, {config.hidden_size}H, "
          f"{config.num_attention_heads}Q/{config.num_key_value_heads}KV")

    print(f"\nPrompt: {args.prompt}\n")

    # Qwen3 is instruction-tuned — wrap in chat template
    prompt_text = args.prompt
    if args.model == "qwen3-8b":
        prompt_text = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{args.prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    result = generate(
        model, tokenizer, prompt_text,
        max_new_tokens=args.max_tokens, temperature=args.temperature, device=device
    )

    print(f"\nTokens: {result['tokens_generated']}")
    print(f"Speed:  {result['tokens_per_second']:.1f} tok/s")
    print(f"TTFT:   {result['ttft']*1000:.1f} ms")
    print(f"TPOT:   {result['tpot']*1000:.2f} ms")


if __name__ == "__main__":
    main()
