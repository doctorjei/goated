// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// What the kernels for RDNA3 have in common

#include <cstring>
#include <ATen/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include "rdna_wmma.cuh"

namespace rdna3
{

inline bool supported(int device) { return !strncmp(at::cuda::getDeviceProperties(device)->gcnArchName, "gfx11", 5); }

inline bool dense(const at::Tensor& t, int64_t numel) { return t.is_cuda() && t.is_contiguous() && t.numel() == numel; }

typedef _Float16 half2_v __attribute__((ext_vector_type(2)));
typedef float float4_v __attribute__((ext_vector_type(4)));
// 16 bytes on their way through registers. uint4 is a struct: the compiler leaves one in memory that is only copied
typedef uint32_t quad __attribute__((ext_vector_type(4)));

// Takes a copy: __builtin_bit_cast of an element of a vector reads element 0, whichever it is given
__device__ __forceinline__ half2_v as_half2(uint32_t v) { return __builtin_bit_cast(half2_v, v); }

__device__ __forceinline__ uint32_t narrow(float x, float y)
{
    half2_v v;
    v.x = (_Float16) x;
    v.y = (_Float16) y;
    return __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ float sigmoid(float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }

// Orders LDS alone: __syncthreads would also drain the loads in flight for the next step
__device__ __forceinline__ __attribute__((convergent)) void lds_barrier()
{
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ half16_t fragment(quad a, quad b)
{
    const quad v[2] = { a, b };
    half16_t r;
    __builtin_memcpy(&r, v, sizeof(r));
    return r;
}

__device__ __forceinline__ half16_t lds_fragment(const half* p) { return fragment(((const quad*) p)[0], ((const quad*) p)[1]); }

}  // namespace rdna3
