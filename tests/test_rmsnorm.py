import torch
import torch.nn as nn
import sys
import os

# Append the build path directly so we don't need to reinstall repeatedly during dev
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../bindings')))

# Import the PyTorch module for baseline comparison
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.layers import RMSNorm

# Try to import our newly compiled library
try:
    import custom_hip_ops
except ImportError:
    print("Error: custom_hip_ops module not found. Did you compile the bindings?")
    sys.exit(1)

def test_rmsnorm(batch_size=4, seq_len=128, hidden_size=1536, dtype=torch.float32, device="cuda"):
    print(f"Testing RMSNorm | Type: {dtype} | Sequence: {batch_size}x{seq_len} | Hidden: {hidden_size}")
    
    x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype)
    
    # The PyTorch baseline layer
    baseline_layer = RMSNorm(hidden_size, eps=1e-6).to(device).to(dtype)
    
    # Run PyTorch Baseline
    torch_output = baseline_layer(x)
    
    # Run Custom HIP Kernel
    hip_output = custom_hip_ops.rmsnorm_forward(x, baseline_layer.weight, baseline_layer.eps)
    
    # Compare
    max_diff = torch.max(torch.abs(torch_output - hip_output)).item()
    print(f"Max Absolute Difference: {max_diff}")
    
    # Validate tolerance depending on precision
    tol = 2e-5 if dtype == torch.float32 else 5e-2
    assert torch.allclose(torch_output, hip_output, atol=tol, rtol=tol), f"Mismatch exceeds tolerance! Max diff: {max_diff}"
    print("✅ Numerical Equivalence PASSED!\n")

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA/ROCm not available, skipping.")
        sys.exit(0)
        
    print("--- RMSNorm Kernel Validation ---")
    torch.manual_seed(42)
    test_rmsnorm(dtype=torch.float32)
    test_rmsnorm(dtype=torch.float16)
    test_rmsnorm(dtype=torch.bfloat16)
