#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>
#include <cassert>
#include <initializer_list>
#include <string>
#include <stdexcept>

// Lightweight tensor: (pointer, shape, dtype) tuple. No autograd, no refcount.
// Memory owned externally by MemoryManager.

enum class DType : uint8_t {
    FP16  = 0,
    FP32  = 1,
    BF16  = 2,   // load-time only, converted to FP16
    INT16 = 3,
    INT32 = 4,
    INT4  = 5,   // TODO: packed nibbles for weight quantization
};

inline size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::FP16:  return 2;
        case DType::FP32:  return 4;
        case DType::BF16:  return 2;
        case DType::INT16: return 2;
        case DType::INT32: return 4;
        case DType::INT4:  return 1;
        default: return 0;
    }
}

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::FP16:  return "fp16";
        case DType::FP32:  return "fp32";
        case DType::BF16:  return "bf16";
        case DType::INT16: return "int16";
        case DType::INT32: return "int32";
        case DType::INT4:  return "int4";
        default: return "unknown";
    }
}

static constexpr int MAX_DIMS = 8;

struct Tensor {
    void* data = nullptr;
    int ndim = 0;
    int64_t shape[MAX_DIMS] = {};
    int64_t stride[MAX_DIMS] = {};
    DType dtype = DType::FP16;

    Tensor() = default;

    Tensor(void* data, DType dtype, std::initializer_list<int64_t> dims)
        : data(data), ndim(static_cast<int>(dims.size())), dtype(dtype)
    {
        assert(ndim <= MAX_DIMS);
        int i = 0;
        for (auto d : dims) shape[i++] = d;
        compute_strides();
    }

    int64_t numel() const {
        if (ndim == 0) return 0;
        int64_t n = 1;
        for (int i = 0; i < ndim; i++) n *= shape[i];
        return n;
    }

    int64_t nbytes() const {
        if (dtype == DType::INT4) return (numel() + 1) / 2;
        return numel() * dtype_size(dtype);
    }

    void* fp16_ptr() const { assert(dtype == DType::FP16); return data; }
    float* fp32() const { assert(dtype == DType::FP32); return static_cast<float*>(data); }
    int16_t* i16() const { assert(dtype == DType::INT16); return static_cast<int16_t*>(data); }
    int32_t* i32() const { assert(dtype == DType::INT32); return static_cast<int32_t*>(data); }
    uint16_t* u16() const { return reinterpret_cast<uint16_t*>(data); }

    Tensor view(std::initializer_list<int64_t> new_shape) const {
        Tensor t;
        t.data = data;
        t.dtype = dtype;
        t.ndim = static_cast<int>(new_shape.size());
        int i = 0;
        for (auto d : new_shape) t.shape[i++] = d;
        t.compute_strides();
        return t;
    }

    Tensor slice_dim0(int64_t start, int64_t end) const {
        assert(ndim > 0 && start >= 0 && end <= shape[0] && start < end);
        Tensor t = *this;
        t.shape[0] = end - start;
        t.data = static_cast<char*>(data) + start * stride[0] * dtype_size(dtype);
        return t;
    }

    void* offset_bytes(int64_t byte_offset) const {
        return static_cast<char*>(data) + byte_offset;
    }

    bool empty() const { return data == nullptr || numel() == 0; }

    std::string shape_str() const {
        std::string s = "(";
        for (int i = 0; i < ndim; i++) {
            if (i > 0) s += ", ";
            s += std::to_string(shape[i]);
        }
        return s + ")";
    }

private:
    void compute_strides() {
        if (ndim == 0) return;
        stride[ndim - 1] = 1;
        for (int i = ndim - 2; i >= 0; i--)
            stride[i] = stride[i + 1] * shape[i + 1];
    }
};

inline bool same_shape(const Tensor& a, const Tensor& b) {
    if (a.ndim != b.ndim) return false;
    for (int i = 0; i < a.ndim; i++)
        if (a.shape[i] != b.shape[i]) return false;
    return true;
}
