#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../include/dequant.h"

// INT4 unpacking: qweight(in/8, out) → weight(out, in) FP16
//
// Each int32 in qweight holds 8 × 4-bit values packed along the input dimension.
// Thread grid: each thread unpacks one (in_row, out_col) element.
//
// GPTQ v1 zero-point offset: dequant = (w_int4 - (z_int4 + 1)) * scale

__global__ void dequant_int4_kernel(
    const int32_t* __restrict__ qweight,   // (in/pack, out)
    const int32_t* __restrict__ qzeros,    // (groups, out/pack)
    const __half*  __restrict__ scales,    // (groups, out)
    const int32_t* __restrict__ g_idx,     // (in,)
    __half*        __restrict__ output,    // (out, in) row-major
    int in_features, int out_features,
    int pack_factor   // 8 for 4-bit
) {
    int in_idx  = blockIdx.x * blockDim.x + threadIdx.x;
    int out_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (in_idx >= in_features || out_idx >= out_features) return;

    // Unpack 4-bit weight from qweight
    int packed_row = in_idx / pack_factor;
    int bit_pos    = (in_idx % pack_factor) * 4;
    int32_t packed_w = qweight[packed_row * out_features + out_idx];
    int w_int4 = (packed_w >> bit_pos) & 0xF;

    // Unpack zero point from qzeros
    int group = g_idx[in_idx];
    int z_packed_col = out_idx / pack_factor;
    int z_bit_pos    = (out_idx % pack_factor) * 4;
    int32_t packed_z = qzeros[group * (out_features / pack_factor) + z_packed_col];
    int z_int4 = (packed_z >> z_bit_pos) & 0xF;

    // Scale
    float scale = __half2float(scales[group * out_features + out_idx]);

    // Dequant (GPTQ v1: subtract z+1)
    float dequantized = (float(w_int4) - float(z_int4 + 1)) * scale;

    // Write transposed: output is (out_features, in_features)
    output[out_idx * in_features + in_idx] = __float2half(dequantized);
}

void launch_dequant_int4(
    const int32_t* qweight,
    const int32_t* qzeros,
    const __half*  scales,
    const int32_t* g_idx,
    __half*        output,
    int in_features, int out_features,
    int group_size, int bits
) {
    int pack_factor = 32 / bits;

    // 2D grid: (in_features, out_features)
    dim3 block(16, 16);
    dim3 grid(
        (in_features  + block.x - 1) / block.x,
        (out_features + block.y - 1) / block.y
    );

    hipLaunchKernelGGL(dequant_int4_kernel, grid, block, 0, 0,
        qweight, qzeros, scales, g_idx, output,
        in_features, out_features, pack_factor);
}
