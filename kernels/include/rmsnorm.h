#pragma once

void launch_rmsnorm_f16(const void* input, const void* weight, void* output, int batch_tokens, int hidden_size, float eps);
