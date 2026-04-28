import torch
import sys
import os
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../bindings')))
try:
    import custom_hip_ops
except ImportError:
    print("Error: custom_hip_ops not built.")
    sys.exit(1)

def test_swiglu(dtype=torch.float32):
    print(f"\n--- SwiGLU Kernel Validation | Type: {dtype} ---")
    batch_size = 4
    seq_len = 128
    intermediate_size = 8960
    
    gate_pt = torch.randn(batch_size, seq_len, intermediate_size, dtype=dtype, device='cuda')
    up_pt = torch.randn(batch_size, seq_len, intermediate_size, dtype=dtype, device='cuda')
    
    gate_hip = gate_pt.clone()
    up_hip = up_pt.clone()
    
    out_pt = F.silu(gate_pt) * up_pt  # reference
    
    custom_hip_ops.swiglu_forward_inplace(gate_hip, up_hip)  # HIP kernel
    out_hip = gate_hip
    
    # Compare
    diff = (out_pt - out_hip).abs().max().item()
    print(f"Max Absolute Diff: {diff}")
    
    if dtype == torch.float32:
        threshold = 1e-4
    elif dtype == torch.float16:
        threshold = 0.05
    else:
        threshold = 0.1
        
    if diff > threshold:
        print("❌ Numerical Equivalence FAILED!")
    else:
        print("✅ Numerical Equivalence PASSED!")

if __name__ == "__main__":
    torch.manual_seed(42)
    test_swiglu(torch.float32)
    test_swiglu(torch.float16)
    test_swiglu(torch.bfloat16)
