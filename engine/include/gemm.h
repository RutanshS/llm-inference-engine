#pragma once

#include "tensor.h"
#include <hipblas/hipblas.h>

// hipBLAS GEMM wrapper. Handles row-major ↔ column-major internally.
// FP16 inputs, FP32 accumulation.
// HAL: swap hipblasCreate → cublasCreate, hipblasGemmEx → cublasGemmEx for CUDA.

class GemmContext {
public:
    GemmContext();
    ~GemmContext();

    GemmContext(const GemmContext&) = delete;
    GemmContext& operator=(const GemmContext&) = delete;

    // output(M,N) = input(M,K) × weight^T(K,N)
    void linear(const Tensor& input, const Tensor& weight, Tensor& output);
    void linear_bias(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output);

    // C(batch,M,N) = A(batch,M,K) × B^T(batch,N,K)  —  scaled QK^T
    void batched_matmul_ABt(const Tensor& A, const Tensor& B, Tensor& C, float alpha = 1.0f);

    // C(batch,M,N) = A(batch,M,K) × B(batch,K,N)  —  attn × V
    void batched_matmul_AB(const Tensor& A, const Tensor& B, Tensor& C);

    hipblasHandle_t handle() const { return handle_; }

private:
    hipblasHandle_t handle_;
};
