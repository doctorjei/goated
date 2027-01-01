// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// What the Goat kernels need from the GPU they are built for. They were written for RDNA 3.5; everything that differs between AMD
// and NVIDIA is in this file.

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

namespace goat
{

#if RTC_ROCM

/// Global memory (address space 1). Through a generic pointer the compiler emits flat loads, which also
/// count against lgkmcnt: the first LDS wait would then wait for every code load in flight.
template<class T>
using Global = const __attribute__((address_space(1))) T;

using f16 = _Float16;
template<class T, int N>
using Vec = T __attribute__((ext_vector_type(N)));
using half2_t = Vec<f16, 2>;

RTC_INLINE half2_t AsHalf2(u32 bits) { return __builtin_bit_cast(half2_t, bits); }

template<class T>
RTC_INLINE T LoadUncached(Global<T>* p) { return __builtin_nontemporal_load(p); }
/// 32 bits at any byte.
RTC_INLINE u32 LoadUncachedWord(Global<u8>* p) {
  using Word = __attribute__((aligned(1))) u32;
  return __builtin_nontemporal_load(reinterpret_cast<Global<Word>*>(p));
}

// Fences against the optimizer: a value stays in a vector register, or in a scalar one; loads stay in order.
#define GOAT_COPY __builtin_memcpy
#define GOAT_KEEP(v) asm volatile("" : "+v"(v))
#define GOAT_SCALAR(v) asm("" : "+s"(v))
#define GOAT_ORDER() asm volatile("" ::: "memory")

/// acc + a.x * b.x + a.y * b.y
RTC_INLINE float Dot2(half2_t a, half2_t b, float acc) { return __builtin_amdgcn_fdot2(a, b, acc, false); }
/// Bits shift .. shift + 31 of high:low, for a shift below 32.
RTC_INLINE u32 ShiftPair(u32 high, u32 low, u32 shift) { return __builtin_amdgcn_alignbit(high, low, shift); }
/// A value that all lanes of a wave share.
RTC_INLINE int Uniform(int v) { return __builtin_amdgcn_readfirstlane(v); }
/// Lane `lane`'s v, in every lane.
RTC_INLINE int ReadLane(int v, int lane) { return __builtin_amdgcn_readlane(v, lane); }
RTC_INLINE u32 Ballot(bool v) { return __builtin_amdgcn_ballot_w32(v); }
/// A barrier for shared memory alone: __syncthreads would also wait for every global load in flight.
RTC_INLINE void SyncShared() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template<class Set>
RTC_INLINE int LowestBit(Set s) { return __builtin_ctzg(s); }
template<class Set>
RTC_INLINE int CountBits(Set s) { return __builtin_popcountg(s); }

#else

template<class T>
using Global = const T;

struct f16 {
  rtc_half h;
  f16() = default;
  RTC_INLINE explicit f16(float v) : h(rtc_f_to_h(v)) {}
  RTC_INLINE operator float() const { return rtc_h_to_f(h); }
};

template<class T, int N>
struct alignas(sizeof(T) * N % 16 == 0 ? 16 : alignof(T)) Vec {
  T e[N];
  RTC_INLINE T& operator[](int i) { return e[i]; }
  RTC_INLINE const T& operator[](int i) const { return e[i]; }
};
template<class T>
struct alignas(sizeof(T) * 4) Vec<T, 4> {
  T x, y, z, w;
  RTC_INLINE T& operator[](int i) { return (&x)[i]; }
  RTC_INLINE const T& operator[](int i) const { return (&x)[i]; }
};
struct half2_t {
  rtc_half2 v;
  half2_t() = default;
  RTC_INLINE half2_t(rtc_half2 a) : v(a) {}
  RTC_INLINE half2_t(f16 x, f16 y) : v(rtc_h2_pack(x.h, y.h)) {}
};
RTC_INLINE half2_t operator-(half2_t a, half2_t b) { return rtc_h2_sub(a.v, b.v); }
RTC_INLINE half2_t AsHalf2(u32 bits) { return rtc_h2_from_u32(bits); }

template<class T>
RTC_INLINE T LoadUncached(Global<T>* p) { return *p; }
RTC_INLINE u32 LoadUncachedWord(Global<u8>* p) {
  struct __attribute__((packed)) Word {
    u32 w;
  };
  return reinterpret_cast<Global<Word>*>(p)->w;
}

#define GOAT_COPY memcpy
#define GOAT_KEEP(v) ((void) 0)
#define GOAT_SCALAR(v) ((void) 0)
#define GOAT_ORDER() ((void) 0)

RTC_INLINE float Dot2(half2_t a, half2_t b, float acc) {
  const float2 x = rtc_h2_to_f2(a.v), y = rtc_h2_to_f2(b.v);
  return fmaf(x.y, y.y, fmaf(x.x, y.x, acc));
}
RTC_INLINE u32 ShiftPair(u32 high, u32 low, u32 shift) { return __funnelshift_r(low, high, shift); }
RTC_INLINE int Uniform(int v) { return v; }
RTC_INLINE int ReadLane(int v, int lane) { return __shfl_sync(0xffffffffu, v, lane); }
RTC_INLINE u32 Ballot(bool v) { return __ballot_sync(0xffffffffu, v); }
RTC_INLINE void SyncShared() { __syncthreads(); }

RTC_INLINE int LowestBit(u64 s) { return __ffsll((long long) s) - 1; }
RTC_INLINE int CountBits(u64 s) { return __popcll(s); }
RTC_INLINE int LowestBit(unsigned __int128 s) {
  const auto low = (u64) s;
  return low != 0 ? LowestBit(low) : 64 + LowestBit((u64)(s >> 64));
}
RTC_INLINE int CountBits(unsigned __int128 s) { return CountBits((u64) s) + CountBits((u64)(s >> 64)); }

#endif

// The matrix instructions: acc += a * b, 16 rows of weights by 16 values by 16 tokens over a wave. How the
// operands and the sums are spread over the lanes differs.
using v8f = Vec<float, 8>;

#if RTC_ROCM

/// A lane holds one row of a, whole, and one token of b.
inline constexpr int kLaneRows = 1;
using WeightPart = Vec<f16, 16>;
using TokenPart = Vec<f16, 16>;
RTC_INLINE int LaneRow(int lane, int) { return lane & 15; }
RTC_INLINE TokenPart LoadTokens(const f16* first, int stride, int lane) {
  TokenPart b;
  __builtin_memcpy(&b, first + (lane & 15) * stride, 32);
  return b;
}
/// The row and the token of sum k of a lane.
RTC_INLINE int SumOfRow(int lane, int k) { return (lane >> 4) + 2 * k; }
RTC_INLINE int SumOfToken(int lane, int) { return lane & 15; }
// Written as assembly: through the builtin, gfx1151's 16-bit lowering rebuilt the decoded operand before
// every instruction.
RTC_INLINE void MatrixMultiply(v8f& acc, const WeightPart& a, const TokenPart& b) {
  using u32x8 = __attribute__((__vector_size__(32))) u32;
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
      : "+v"(acc)
      : "v"(__builtin_bit_cast(u32x8, a)), "v"(__builtin_bit_cast(u32x8, b)));
}

#else

/// Two mma.m16n8k16, eight tokens each. A lane holds values 2 c, 2 c + 1, 2 c + 8 and 2 c + 9 (c = lane % 4)
/// of rows lane / 4 and lane / 4 + 8, and the same values of tokens lane / 4 and lane / 4 + 8.
inline constexpr int kLaneRows = 2;
struct WeightPart {
  half2_t v[4];
};
struct TokenPart {
  u32 v[4];
};
RTC_INLINE int LaneRow(int lane, int k) { return (lane >> 2) + 8 * k; }
RTC_INLINE TokenPart LoadTokens(const f16* first, int stride, int lane) {
  const f16* p = first + (lane >> 2) * stride + 2 * (lane & 3);
  const auto at = [&](int i) { return *reinterpret_cast<const u32*>(p + i); };
  return {{at(0), at(8), at(8 * stride), at(8 * stride + 8)}};
}
RTC_INLINE int SumOfRow(int lane, int k) { return (lane >> 2) + 8 * (k >> 1 & 1); }
RTC_INLINE int SumOfToken(int lane, int k) { return 2 * (lane & 3) + (k & 1) + 8 * (k >> 2); }
RTC_INLINE void MatrixMultiply(v8f& acc, const WeightPart& a, const TokenPart& b) {
  const auto bits = [](half2_t h) { return *reinterpret_cast<const u32*>(&h); };
  const u32 a0 = bits(a.v[0]), a1 = bits(a.v[1]), a2 = bits(a.v[2]), a3 = bits(a.v[3]);
RTC_UNROLL
  for (int n = 0; n < 2; ++n)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[4 * n]), "+f"(acc[4 * n + 1]), "+f"(acc[4 * n + 2]), "+f"(acc[4 * n + 3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.v[2 * n]), "r"(b.v[2 * n + 1]));
}

#endif

/// Over the lanes that differ in the bits O .. END / 2 of their number
template<int O, int END>
RTC_INLINE float xor_sum(float v) {
  if constexpr (O < END)
    return xor_sum<O * 2, END>(v + rtc_shfl_xor(v, O));
  else
    return v;
}

template<class T, int N>
struct Array {
  T e[N];
  RTC_INLINE T& operator[](int i) { return e[i]; }
  RTC_INLINE const T& operator[](int i) const { return e[i]; }
  RTC_INLINE const T* data() const { return e; }
};

}  // namespace goat
