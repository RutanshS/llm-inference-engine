#include "gemm.h"
#include <stdexcept>
#include <cstdio>
#include <hip/hip_fp16.h>

#define HIPBLAS_CHECK(call) do {                                          \
    hipblasStatus_t status = (call);                                      \
    if (status != HIPBLAS_STATUS_SUCCESS) {                               \
        fprintf(stderr, "hipBLAS error at %s:%d: status=%d\n",            \
                __FILE__, __LINE__, (int)status);                         \
        throw std::runtime_error("hipBLAS call failed");                  \
    }                                                                     \
} while(0)

GemmContext::GemmContext() { HIPBLAS_CHECK(hipblasCreate(&handle_)); }
GemmContext::~GemmContext() { hipblasDestroy(handle_); }

void GemmContext::linear(const Tensor& input, const Tensor& weight, Tensor& output) {
    // Row-major → col-major trick:
    // output^T(N,M) = weight(N,K) × input^T(K,M)
    int M = static_cast<int>(input.shape[0]);
    int K = static_cast<int>(input.shape[1]);
    int N = static_cast<int>(weight.shape[0]);
    float alpha = 1.0f, beta = 0.0f;

    HIPBLAS_CHECK(hipblasGemmEx(
        handle_,
        HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        weight.data, HIPBLAS_R_16F, K,
        input.data,  HIPBLAS_R_16F, K,
        &beta,
        output.data, HIPBLAS_R_16F, N,
        HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT
    ));
}

__global__ void add_bias_kernel(
    __half* __restrict__ output,
    const __half* __restrict__ bias,
    int M, int N
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (n < N && m < M) {
        float val = __half2float(output[m * N + n]) + __half2float(bias[n]);
        output[m * N + n] = __float2half(val);
    }
}

void GemmContext::linear_bias(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output) {
    this->linear(input, weight, output);

    int M = static_cast<int>(input.shape[0]);
    int N = static_cast<int>(weight.shape[0]);
    int threads = 256;

    hipLaunchKernelGGL(add_bias_kernel, dim3((N + threads - 1) / threads, M), dim3(threads), 0, 0,
                       static_cast<__half*>(output.data),
                       static_cast<const __half*>(bias.data), M, N);
}

void GemmContext::batched_matmul_ABt(const Tensor& A, const Tensor& B, Tensor& C, float alpha) {
    // Per batch: C_i = alpha * A_i × B_i^T
    int batch = static_cast<int>(A.shape[0]);
    int M = static_cast<int>(A.shape[1]);
    int K = static_cast<int>(A.shape[2]);
    int N = static_cast<int>(B.shape[1]);
    float beta = 0.0f;

    HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
        handle_,
        HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        B.data, HIPBLAS_R_16F, K, (int64_t)(N * K),
        A.data, HIPBLAS_R_16F, K, (int64_t)(M * K),
        &beta,
        C.data, HIPBLAS_R_16F, N, (int64_t)(M * N),
        batch, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT
    ));
}

void GemmContext::batched_matmul_AB(const Tensor& A, const Tensor& B, Tensor& C) {
    // Per batch: C_i = A_i × B_i
    int batch = static_cast<int>(A.shape[0]);
    int M = static_cast<int>(A.shape[1]);
    int K = static_cast<int>(A.shape[2]);
    int N = static_cast<int>(B.shape[2]);
    float alpha = 1.0f, beta = 0.0f;

    // Row-major: C^T(N,M) = B^T(N,K) × A^T(K,M)
    HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
        handle_,
        HIPBLAS_OP_N, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        B.data, HIPBLAS_R_16F, N, (int64_t)(K * N),
        A.data, HIPBLAS_R_16F, K, (int64_t)(M * K),
        &beta,
        C.data, HIPBLAS_R_16F, N, (int64_t)(M * N),
        batch, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT
    ));
}
