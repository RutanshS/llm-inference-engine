#pragma once

#include <cstdint>
#include <hip/hip_fp16.h>

void launch_dequant_int4(
    const int32_t* qweight,
    const int32_t* qzeros,
    const __half*  scales,
    const int32_t* g_idx,
    __half*        output,
    int in_features, int out_features,
    int group_size, int bits
);
