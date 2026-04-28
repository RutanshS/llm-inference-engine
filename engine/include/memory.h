#pragma once

#include "tensor.h"
#include <vector>
#include <cstdio>

// Tracks every hipMalloc'd pointer; frees all at shutdown.
// No pool — inference allocates at init and reuses.

class MemoryManager {
public:
    Tensor allocate(std::initializer_list<int64_t> shape, DType dtype);
    Tensor allocate(const std::vector<int64_t>& shape, DType dtype);
    Tensor allocate_like(const Tensor& ref);

    void free_tensor(Tensor& t);
    void free_all();

    size_t bytes_allocated() const { return total_bytes_; }
    size_t num_allocations() const { return allocations_.size(); }

    ~MemoryManager();

private:
    std::vector<void*> allocations_;
    size_t total_bytes_ = 0;
};

void copy_to_device(Tensor& dst, const void* host_src, size_t nbytes);
void copy_to_host(void* host_dst, const Tensor& src, size_t nbytes);
void zero_tensor(Tensor& t);
