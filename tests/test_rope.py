import torch
import sys
import os

# Ensure bindings are in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../bindings')))
try:
    import custom_hip_ops
except ImportError:
    print("Error: custom_hip_ops not built.")
    sys.exit(1)

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def test_rope(dtype=torch.float32):
    print(f"\n--- RoPE Kernel Validation | Type: {dtype} ---")
    batch_size = 2
    seq_len = 128
    num_q_heads = 12
    num_kv_heads = 2
    head_dim = 128
    
    # Setup inputs
    q = torch.randn(batch_size, seq_len, num_q_heads, head_dim, dtype=dtype, device='cuda')
    k = torch.randn(batch_size, seq_len, num_kv_heads, head_dim, dtype=dtype, device='cuda')
    pos = torch.arange(seq_len, device='cuda').unsqueeze(0).expand(batch_size, -1).contiguous()
    
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device='cuda') / head_dim))

    # PyTorch Native Math Setup
    inv_freq_expanded = inv_freq[None, :, None].float().expand(batch_size, -1, 1)
    position_ids_expanded = pos[:, None, :].float()
    freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(1).to(dtype)
    sin = emb.sin().unsqueeze(1).to(dtype)
    
    # Native Pass
    q_pt = q.transpose(1, 2).clone()
    k_pt = k.transpose(1, 2).clone()
    q_embed = (q_pt * cos) + (rotate_half(q_pt) * sin)
    k_embed = (k_pt * cos) + (rotate_half(k_pt) * sin)
    
    # Custom HIP Pass
    q_hip = q.clone().contiguous()
    k_hip = k.clone().contiguous()
    custom_hip_ops.rope_forward(q_hip, k_hip, pos, inv_freq)
    
    # Compare
    q_hip_t = q_hip.transpose(1, 2)
    k_hip_t = k_hip.transpose(1, 2)
    
    q_diff = (q_embed - q_hip_t).abs().max().item()
    k_diff = (k_embed - k_hip_t).abs().max().item()
    
    print(f"Max Abs Q Diff: {q_diff}")
    print(f"Max Abs K Diff: {k_diff}")
    
    threshold = 5e-5 if dtype == torch.float32 else 0.05
    if q_diff > threshold or k_diff > threshold:
        print("❌ Numerical Equivalence FAILED!")
    else:
        print("✅ Numerical Equivalence PASSED!")

if __name__ == "__main__":
    torch.manual_seed(42)
    test_rope(torch.float32)
    test_rope(torch.float16)
    test_rope(torch.bfloat16)
