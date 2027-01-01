// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// What the kernels for RDNA3 have in common

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

// hipRTC has these in a namespace of its own, and structs shared with the launchers use them
using uint8_t = u8;
using uint16_t = u16;
using uint32_t = u32;
using uint64_t = u64;

typedef _Float16 half2_v __attribute__((ext_vector_type(2)));
typedef float float4_v __attribute__((ext_vector_type(4)));
typedef u32 uint2_v __attribute__((ext_vector_type(2)));
// 16 bytes on their way through registers. uint4 is a struct: the compiler leaves one in memory that is only copied
typedef u32 uint4_v __attribute__((ext_vector_type(4)));

typedef _Float16 half16_t __attribute__((ext_vector_type(16)));
typedef float float8_t __attribute__((ext_vector_type(8)));

// Takes a copy: __builtin_bit_cast of an element of a vector reads element 0, whichever it is given
RTC_INLINE half2_v as_half2(u32 v) { return __builtin_bit_cast(half2_v, v); }

RTC_INLINE u32 narrow(float x, float y)
{
    half2_v v;
    v.x = (_Float16) x;
    v.y = (_Float16) y;
    return __builtin_bit_cast(u32, v);
}

RTC_INLINE float sigmoid(float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }

// Orders LDS alone: __syncthreads would also drain the loads in flight for the next step
RTC_INLINE __attribute__((convergent)) void lds_barrier()
{
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

// Every lane receives the sum over the wave
RTC_INLINE float wave_sum(float v)
{
    v += rtc_permlanex16(v);
    v += rtc_dpp<RTC_DPP_ROW_XMASK(8)>(v);
    v += rtc_dpp<RTC_DPP_ROW_XMASK(4)>(v);
    v += rtc_dpp<RTC_DPP_QUAD_XOR2>(v);
    v += rtc_dpp<RTC_DPP_QUAD_XOR1>(v);
    return v;
}

// Lane 0 alone receives it
RTC_INLINE float wave_sum_lane0(float v)
{
    v += rtc_permlanex16(v);
    v += rtc_dpp<RTC_DPP_ROW_SHL(8)>(v);
    v += rtc_dpp<RTC_DPP_ROW_SHL(4)>(v);
    v += rtc_dpp<RTC_DPP_ROW_SHL(2)>(v);
    v += rtc_dpp<RTC_DPP_ROW_SHL(1)>(v);
    return v;
}

// Over the lanes that differ in the bits O .. END / 2 of their number
template <int O, int END>
RTC_INLINE float xor_sum(float v)
{
    if constexpr (O < END) return xor_sum<O * 2, END>(v + rtc_shfl_xor(v, O));
    else return v;
}

template <int O, int END>
RTC_INLINE float xor_max(float v)
{
    if constexpr (O < END) return xor_max<O * 2, END>(rtc_fmaxf(v, rtc_shfl_xor(v, O)));
    else return v;
}

// Operands of the matrix cores
RTC_INLINE half16_t fragment(uint4_v a, uint4_v b)
{
    const uint4_v v[2] = { a, b };
    return __builtin_bit_cast(half16_t, v);
}

RTC_INLINE half16_t lds_fragment(const rtc_half* p) { return fragment(((const uint4_v*) p)[0], ((const uint4_v*) p)[1]); }

// Product of 16x16x16: element i of lane l is row 2 * i + l / 16 of x, which has a row to a lane, times the lane's own y
RTC_INLINE float8_t wmma(half16_t x, half16_t y, float8_t sum)
{
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, y, sum);
}

// Four values with an index that is not a constant, by selects: an array would end up in memory
typedef int int4_v __attribute__((ext_vector_type(4)));
RTC_INLINE int pick(int4_v a, int i) { return i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w; }
