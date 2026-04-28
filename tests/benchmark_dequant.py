"""Dequantization microbenchmark — isolates INT4 unpack overhead from GEMM.

Usage: python tests/benchmark_dequant.py
"""

import os, sys, time, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.layers import QuantLinear

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def benchmark_dequant_isolation():
    """Time the dequantization kernel alone (no GEMM) to measure overhead."""
    print("=" * 70)
    print("DEQUANTIZATION MICROBENCHMARK")
    print("=" * 70)

    # Simulate a gate_proj: (4096 in, 12288 out) — largest linear in Qwen3-8B
    in_f, out_f, bits, gs = 4096, 12288, 4, 128
    ql = QuantLinear(in_f, out_f, bits, gs)

    # Fill with random packed values
    ql.qweight = torch.randint(-2**31, 2**31 - 1, ql.qweight.shape, dtype=torch.int32, device=DEVICE)
    ql.qzeros = torch.randint(-2**31, 2**31 - 1, ql.qzeros.shape, dtype=torch.int32, device=DEVICE)
    ql.scales = torch.randn(ql.scales.shape, dtype=torch.float16, device=DEVICE) * 0.01
    ql.g_idx = torch.arange(in_f, dtype=torch.int32, device=DEVICE) // gs

    # Warmup
    for _ in range(3):
        _ = ql._dequantize()
    torch.cuda.synchronize()

    # Timed runs
    N = 20
    times = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        w = ql._dequantize()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    mean_ms = sum(times) / len(times) * 1000
    min_ms = min(times) * 1000
    print(f"\n  Layer: gate_proj ({in_f} → {out_f})")
    print(f"  Dequant mean: {mean_ms:.2f} ms  (min: {min_ms:.2f} ms)")
    print(f"  Output shape: {w.shape}, dtype: {w.dtype}")

    # For comparison: a plain FP16 matmul of the same size
    x = torch.randn(1, in_f, dtype=torch.float16, device=DEVICE)
    w_fp16 = torch.randn(out_f, in_f, dtype=torch.float16, device=DEVICE)

    for _ in range(3):
        _ = x @ w_fp16.T
    torch.cuda.synchronize()

    gemm_times = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = x @ w_fp16.T
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gemm_times.append(t1 - t0)

    gemm_ms = sum(gemm_times) / len(gemm_times) * 1000
    print(f"\n  Pure GEMM (same dims, FP16): {gemm_ms:.2f} ms")
    print(f"  Dequant overhead: {mean_ms - gemm_ms:.2f} ms ({mean_ms/gemm_ms:.1f}× slower)")
    print(f"  Per-token overhead (7 linears × 36 layers = 252 calls): {252 * (mean_ms - gemm_ms):.0f} ms")

    return mean_ms, gemm_ms


def benchmark_full_forward():
    """Time one full forward pass (all 36 layers) for a single decode token."""
    print("\n" + "=" * 70)
    print("FULL FORWARD PASS — SINGLE TOKEN DECODE")
    print("=" * 70)

    from model.weight_loader import load_model, QWEN3_GPTQ_MODEL_ID
    from model.kv_cache import NativeKVCache

    model, config, model_dir = load_model(model_id=QWEN3_GPTQ_MODEL_ID, device=DEVICE)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    prompt = "Hello"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
    batch_size = 1
    total_max_seq = input_ids.shape[1] + 10

    past_kv = [
        NativeKVCache(batch_size, total_max_seq, config.num_key_value_heads,
                      config.computed_head_dim, device=DEVICE)
        for _ in range(config.num_hidden_layers)
    ]

    # Prefill
    with torch.no_grad():
        _ = model(input_ids, past_key_values=past_kv)

    # Decode timing
    decode_input = torch.tensor([[151643]], device=DEVICE)  # dummy token
    N = 5
    times = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(decode_input, past_key_values=past_kv)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    mean_ms = sum(times) / len(times) * 1000
    print(f"\n  Mean decode step: {mean_ms:.1f} ms  ({1000/mean_ms:.1f} tok/s)")
    print(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Breakdown
    dequant_ms, gemm_ms = 0, 0
    with torch.no_grad():
        torch.cuda.synchronize()
        # Time just the dequant calls
        t0 = time.perf_counter()
        for layer in model.layers:
            attn = layer.attention
            projs = [attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj,
                     layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]
            for proj in projs:
                if hasattr(proj, '_dequantize'):
                    _ = proj._dequantize()
        torch.cuda.synchronize()
        dequant_ms = (time.perf_counter() - t0) * 1000

    print(f"  Dequant only (all 252 linears): {dequant_ms:.1f} ms")
    print(f"  Everything else: {mean_ms - dequant_ms:.1f} ms")
    print(f"  Dequant fraction: {dequant_ms/mean_ms*100:.0f}%")

    return mean_ms


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print()

    dequant_ms, gemm_ms = benchmark_dequant_isolation()
    forward_ms = benchmark_full_forward()

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print(f"""
  Dequant: {dequant_ms:.1f} ms/layer | GEMM: {gemm_ms:.1f} ms | Overhead: {dequant_ms - gemm_ms:.1f} ms
  252 layers/token → {252*(dequant_ms - gemm_ms):.0f} ms total dequant overhead
  C++ engine: 1 dequant kernel + 1 hipBLAS call vs ~6 PyTorch kernel launches
""")
