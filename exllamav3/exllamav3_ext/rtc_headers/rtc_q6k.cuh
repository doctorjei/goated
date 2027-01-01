// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Values in and out of the kernels for GGUF's Q6_K blocks

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#define Q6K_BLOCK_BYTES 210

template <typename T> RTC_INLINE float q6k_load(T v);
template <> RTC_INLINE float q6k_load<rtc_half>(rtc_half v) { return rtc_h_to_f(v); }
template <> RTC_INLINE float q6k_load<float>(float v) { return v; }
RTC_INLINE void q6k_store(rtc_half* p, float v) { *p = rtc_f_to_h(v); }
RTC_INLINE void q6k_store(float* p, float v) { *p = v; }
