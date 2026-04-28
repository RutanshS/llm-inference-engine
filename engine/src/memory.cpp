#include "memory.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <stdexcept>

#define HIP_CHECK(call) do {                                              \
    hipError_t err = (call);                                              \
    if (err != hipSuccess) {                                              \
        fprintf(stderr, "HIP error at %s:%d: %s\n",                      \
                __FILE__, __LINE__, hipGetErrorString(err));              \
        throw std::runtime_error(hipGetErrorString(err));                 \
    }                                                                     \
} while(0)

Tensor MemoryManager::allocate(std::initializer_list<int64_t> shape, DType dtype) {
    Tensor t(nullptr, dtype, shape);
    size_t bytes = t.nbytes();
    if (bytes == 0) return t;

    void* ptr = nullptr;
    HIP_CHECK(hipMalloc(&ptr, bytes));
    t.data = ptr;
    allocations_.push_back(ptr);
    total_bytes_ += bytes;
    return t;
}

Tensor MemoryManager::allocate(const std::vector<int64_t>& shape, DType dtype) {
    Tensor t;
    t.dtype = dtype;
    t.ndim = static_cast<int>(shape.size());
    for (int i = 0; i < t.ndim; i++) t.shape[i] = shape[i];
    if (t.ndim > 0) {
        t.stride[t.ndim - 1] = 1;
        for (int i = t.ndim - 2; i >= 0; i--)
            t.stride[i] = t.stride[i + 1] * t.shape[i + 1];
    }

    size_t bytes = t.nbytes();
    if (bytes == 0) return t;

    void* ptr = nullptr;
    HIP_CHECK(hipMalloc(&ptr, bytes));
    t.data = ptr;
    allocations_.push_back(ptr);
    total_bytes_ += bytes;
    return t;
}

Tensor MemoryManager::allocate_like(const Tensor& ref) {
    std::vector<int64_t> shape(ref.shape, ref.shape + ref.ndim);
    return allocate(shape, ref.dtype);
}

void MemoryManager::free_tensor(Tensor& t) {
    if (!t.data) return;
    auto it = std::find(allocations_.begin(), allocations_.end(), t.data);
    if (it != allocations_.end()) {
        HIP_CHECK(hipFree(t.data));
        total_bytes_ -= t.nbytes();
        allocations_.erase(it);
    }
    t.data = nullptr;
}

void MemoryManager::free_all() {
    for (void* ptr : allocations_) hipFree(ptr);
    allocations_.clear();
    total_bytes_ = 0;
}

MemoryManager::~MemoryManager() { free_all(); }

void copy_to_device(Tensor& dst, const void* host_src, size_t nbytes) {
    HIP_CHECK(hipMemcpy(dst.data, host_src, nbytes, hipMemcpyHostToDevice));
}

void copy_to_host(void* host_dst, const Tensor& src, size_t nbytes) {
    HIP_CHECK(hipMemcpy(host_dst, src.data, nbytes, hipMemcpyDeviceToHost));
}

void zero_tensor(Tensor& t) {
    if (t.data && t.nbytes() > 0)
        HIP_CHECK(hipMemset(t.data, 0, t.nbytes()));
}
