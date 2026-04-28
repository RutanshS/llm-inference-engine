#include <torch/extension.h>
#include "../kernels/include/rmsnorm.h"
#include "../kernels/include/rope.h"
#include "../kernels/include/swiglu.h"
#include "../kernels/include/flash_decode.h"

// All kernels operate in FP16. Inputs are cast as needed.

torch::Tensor rmsnorm_forward(torch::Tensor input, torch::Tensor weight, float eps) {
    TORCH_CHECK(input.is_cuda(), "input must be on CUDA");
    auto input_f16 = input.contiguous().to(torch::kFloat16);
    auto weight_f16 = weight.contiguous().to(torch::kFloat16);
    auto output = torch::empty_like(input_f16);

    int hidden_size = input_f16.size(-1);
    int batch_tokens = input_f16.numel() / hidden_size;

    launch_rmsnorm_f16(input_f16.data_ptr(), weight_f16.data_ptr(),
                       output.data_ptr(), batch_tokens, hidden_size, eps);
    return output.to(input.dtype());
}

void rope_forward(torch::Tensor q, torch::Tensor k, torch::Tensor pos, torch::Tensor inv_freq) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && pos.is_cuda(), "Tensors must be on CUDA");

    // RoPE operates in-place on FP16
    auto q_f16 = q.contiguous().to(torch::kFloat16);
    auto k_f16 = k.contiguous().to(torch::kFloat16);
    auto inv_freq_32 = inv_freq.to(torch::kFloat32);

    int batch_seq_tokens = pos.numel();
    int num_q_heads = q_f16.size(2);
    int num_kv_heads = k_f16.size(2);
    int head_dim = q_f16.size(3);

    launch_rope_f16(q_f16.data_ptr(), k_f16.data_ptr(), pos.data_ptr<int64_t>(),
                    inv_freq_32.data_ptr<float>(), batch_seq_tokens, num_q_heads, num_kv_heads, head_dim);

    // Copy back if original was different dtype
    if (q.dtype() != torch::kFloat16) {
        q.copy_(q_f16.to(q.dtype()));
        k.copy_(k_f16.to(k.dtype()));
    } else {
        q.copy_(q_f16);
        k.copy_(k_f16);
    }
}

void swiglu_forward_inplace(torch::Tensor gate, torch::Tensor up) {
    TORCH_CHECK(gate.is_cuda() && up.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(gate.sizes() == up.sizes(), "Gate and Up must have same shape");

    auto gate_f16 = gate.contiguous().to(torch::kFloat16);
    auto up_f16 = up.contiguous().to(torch::kFloat16);

    launch_swiglu_f16(gate_f16.data_ptr(), up_f16.data_ptr(), gate_f16.numel());

    gate.copy_(gate_f16.to(gate.dtype()));
}

torch::Tensor flash_decode_forward(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache) {
    TORCH_CHECK(q.device().is_cuda(), "q must be on CUDA");

    auto q_f16 = q.contiguous().to(torch::kFloat16);
    auto k_f16 = k_cache.contiguous().to(torch::kFloat16);
    auto v_f16 = v_cache.contiguous().to(torch::kFloat16);

    int batch = q_f16.size(0);
    int num_heads = q_f16.size(1);
    int num_kv_heads = k_f16.size(1);
    int seq_len = k_f16.size(2);
    int head_dim = q_f16.size(3);

    auto out = torch::empty({batch, num_heads, 1, head_dim}, q_f16.options());

    launch_flash_decode_f16(q_f16.data_ptr(), k_f16.data_ptr(), v_f16.data_ptr(),
                            out.data_ptr(), batch, num_heads, num_kv_heads, seq_len, seq_len, head_dim);

    return out.to(q.dtype());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_forward", &rmsnorm_forward, "RMSNorm (HIP, FP16)");
    m.def("rope_forward", &rope_forward, "RoPE (HIP, in-place, FP16)");
    m.def("swiglu_forward_inplace", &swiglu_forward_inplace, "SwiGLU (HIP, in-place, FP16)");
    m.def("flash_decode_forward", &flash_decode_forward, "FlashDecode (HIP, FP16)");
}