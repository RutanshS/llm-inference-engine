cmake_minimum_required(VERSION 3.21)
project(llm-engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- ROCm / HIP ---
# HAL note: for CUDA, replace with find_package(CUDA) and swap hipblas→cublas.
# The kernel launch API is nearly 1:1 (hipLaunchKernelGGL → <<<>>>).

set(ROCM_PATH "/opt/rocm-6.3.4" CACHE PATH "Path to ROCm installation")
if(NOT EXISTS ${ROCM_PATH})
    set(ROCM_PATH "/opt/rocm")
endif()

set(HIP_PATH "${ROCM_PATH}" CACHE PATH "Path to HIP")
set(CMAKE_PREFIX_PATH "${ROCM_PATH};${CMAKE_PREFIX_PATH}")

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx1030")  # RDNA2 — RX 6750 XT
endif()

enable_language(HIP)

find_library(HIPBLAS_LIB hipblas PATHS "${ROCM_PATH}/lib" REQUIRED)
find_library(ROCBLAS_LIB rocblas PATHS "${ROCM_PATH}/lib" REQUIRED)

message(STATUS "ROCm path: ${ROCM_PATH}")
message(STATUS "HIP architectures: ${CMAKE_HIP_ARCHITECTURES}")
message(STATUS "hipBLAS: ${HIPBLAS_LIB}")
message(STATUS "rocBLAS: ${ROCBLAS_LIB}")

# --- Sources ---

set(KERNEL_SOURCES
    kernels/src/rmsnorm.hip
    kernels/src/rope.hip
    kernels/src/swiglu.hip
    kernels/src/flash_decode.hip
    kernels/src/dequant.hip
)

set(ENGINE_HIP_SOURCES
    engine/src/model.hip
    engine/src/kv_cache.hip
    engine/src/gemm.hip
)

set(ENGINE_CPP_SOURCES
    engine/src/memory.cpp
    engine/src/weight_loader.cpp
    engine/src/tokenizer.cpp
    engine/src/generate.cpp
)

# --- Build ---

add_executable(llm-engine
    main.cpp
    ${ENGINE_CPP_SOURCES}
    ${ENGINE_HIP_SOURCES}
    ${KERNEL_SOURCES}
)

target_include_directories(llm-engine PRIVATE
    ${CMAKE_SOURCE_DIR}/engine/include
    ${CMAKE_SOURCE_DIR}/kernels/include
    ${CMAKE_SOURCE_DIR}/third_party
    ${ROCM_PATH}/include
)

target_link_libraries(llm-engine PRIVATE
    ${HIPBLAS_LIB}
    ${ROCBLAS_LIB}
    amdhip64
)

set_source_files_properties(${KERNEL_SOURCES} ${ENGINE_HIP_SOURCES} PROPERTIES
    LANGUAGE HIP
    COMPILE_FLAGS "-O3 --offload-arch=gfx1030 -ffast-math"
)

target_compile_options(llm-engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

target_compile_definitions(llm-engine PRIVATE
    __HIP_PLATFORM_AMD__=1
    ROCM_PATH="${ROCM_PATH}"
)
