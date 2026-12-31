#pragma once

// What the Goat kernels need from the GPU they are built for. The kernels come from the Gufo engine
// (goated-halo, RDNA 3.5) and are kept as they are there; everything that differs between AMD and NVIDIA
// is in this file. The AMD side is the original code of each helper.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

#if defined(USE_ROCM)

/// Global memory (address space 1). Through a generic pointer the compiler emits flat loads, which also
/// count against lgkmcnt: the first LDS wait would then wait for every code load in flight.
template<class T>
using Global = const __attribute__((address_space(1))) T;

using f16 = _Float16;
template<class T, int N>
using Vec = T __attribute__((ext_vector_type(N)));
using half2_t = Vec<f16, 2>;

__device__ __forceinline__ half2_t AsHalf2(std::uint32_t bits) { return __builtin_bit_cast(half2_t, bits); }

template<class T>
__device__ __forceinline__ T LoadUncached(Global<T>* p) { return __builtin_nontemporal_load(p); }
/// 32 bits at any byte.
__device__ __forceinline__ std::uint32_t LoadUncachedWord(Global<std::uint8_t>* p) {
  using Word = __attribute__((aligned(1))) std::uint32_t;
  return __builtin_nontemporal_load(reinterpret_cast<Global<Word>*>(p));
}

// Fences against the optimizer: a value stays in a vector register, or in a scalar one; loads stay in order.
#define GOAT_KEEP(v) asm volatile("" : "+v"(v))
#define GOAT_SCALAR(v) asm("" : "+s"(v))
#define GOAT_ORDER() asm volatile("" ::: "memory")

/// acc + a.x * b.x + a.y * b.y
__device__ __forceinline__ float Dot2(half2_t a, half2_t b, float acc) { return __builtin_amdgcn_fdot2(a, b, acc, false); }
/// Bits shift .. shift + 31 of high:low, for a shift below 32.
__device__ __forceinline__ std::uint32_t ShiftPair(std::uint32_t high, std::uint32_t low, std::uint32_t shift) { return __builtin_amdgcn_alignbit(high, low, shift); }
/// A value that all lanes of a wave share.
__device__ __forceinline__ int Uniform(int v) { return __builtin_amdgcn_readfirstlane(v); }
/// Lane `lane`'s v, in every lane.
__device__ __forceinline__ int ReadLane(int v, int lane) { return __builtin_amdgcn_readlane(v, lane); }
__device__ __forceinline__ std::uint32_t Ballot(bool v) { return __builtin_amdgcn_ballot_w32(v); }
template<class T>
__device__ __forceinline__ T ShuffleXor(T v, int offset) { return __shfl_xor(v, offset, 32); }
/// A partial another workgroup wrote.
__device__ __forceinline__ float LoadShared(const float* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
/// A barrier for shared memory alone: __syncthreads would also wait for every global load in flight.
__device__ __forceinline__ void SyncShared() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template<class Set>
__device__ __forceinline__ int LowestBit(Set s) { return __builtin_ctzg(s); }
template<class Set>
__device__ __forceinline__ int CountBits(Set s) { return __builtin_popcountg(s); }

#else

template<class T>
using Global = const T;

struct f16 {
  __half h;
  f16() = default;
  __device__ __forceinline__ explicit f16(float v) : h(__float2half(v)) {}
  __device__ __forceinline__ operator float() const { return __half2float(h); }
};

template<class T, int N>
struct alignas(sizeof(T) * N % 16 == 0 ? 16 : alignof(T)) Vec {
  T e[N];
  __device__ __forceinline__ T& operator[](int i) { return e[i]; }
  __device__ __forceinline__ const T& operator[](int i) const { return e[i]; }
};
template<class T>
struct alignas(sizeof(T) * 4) Vec<T, 4> {
  T x, y, z, w;
  __device__ __forceinline__ T& operator[](int i) { return (&x)[i]; }
  __device__ __forceinline__ const T& operator[](int i) const { return (&x)[i]; }
};
struct half2_t {
  __half2 v;
  half2_t() = default;
  __device__ __forceinline__ half2_t(__half2 a) : v(a) {}
  __device__ __forceinline__ half2_t(f16 x, f16 y) : v(__halves2half2(x.h, y.h)) {}
};
__device__ __forceinline__ half2_t operator-(half2_t a, half2_t b) { return __hsub2(a.v, b.v); }
__device__ __forceinline__ half2_t AsHalf2(std::uint32_t bits) { return *reinterpret_cast<const __half2*>(&bits); }

template<class T>
__device__ __forceinline__ T LoadUncached(Global<T>* p) { return *p; }
__device__ __forceinline__ std::uint32_t LoadUncachedWord(Global<std::uint8_t>* p) {
  struct __attribute__((packed)) Word {
    std::uint32_t w;
  };
  return reinterpret_cast<Global<Word>*>(p)->w;
}

#define GOAT_KEEP(v) ((void) 0)
#define GOAT_SCALAR(v) ((void) 0)
#define GOAT_ORDER() ((void) 0)

__device__ __forceinline__ float Dot2(half2_t a, half2_t b, float acc) {
  const float2 x = __half22float2(a.v), y = __half22float2(b.v);
  return fmaf(x.y, y.y, fmaf(x.x, y.x, acc));
}
__device__ __forceinline__ std::uint32_t ShiftPair(std::uint32_t high, std::uint32_t low, std::uint32_t shift) { return __funnelshift_r(low, high, shift); }
__device__ __forceinline__ int Uniform(int v) { return v; }
__device__ __forceinline__ int ReadLane(int v, int lane) { return __shfl_sync(0xffffffffu, v, lane); }
__device__ __forceinline__ std::uint32_t Ballot(bool v) { return __ballot_sync(0xffffffffu, v); }
template<class T>
__device__ __forceinline__ T ShuffleXor(T v, int offset) { return __shfl_xor_sync(0xffffffffu, v, offset); }
__device__ __forceinline__ float LoadShared(const float* p) { return *const_cast<const volatile float*>(p); }
__device__ __forceinline__ void SyncShared() { __syncthreads(); }

__device__ __forceinline__ int LowestBit(std::uint64_t s) { return __ffsll((long long) s) - 1; }
__device__ __forceinline__ int CountBits(std::uint64_t s) { return __popcll(s); }
__device__ __forceinline__ int LowestBit(unsigned __int128 s) {
  const auto low = (std::uint64_t) s;
  return low != 0 ? LowestBit(low) : 64 + LowestBit((std::uint64_t)(s >> 64));
}
__device__ __forceinline__ int CountBits(unsigned __int128 s) { return CountBits((std::uint64_t) s) + CountBits((std::uint64_t)(s >> 64)); }

#endif

// The matrix instructions: acc += a * b, 16 rows of weights by 16 values by 16 tokens over a wave. How the
// operands and the sums are spread over the lanes differs.
using v8f = Vec<float, 8>;

#if defined(USE_ROCM)

/// A lane holds one row of a, whole, and one token of b.
inline constexpr int kLaneRows = 1;
using WeightPart = Vec<f16, 16>;
using TokenPart = Vec<f16, 16>;
__device__ __forceinline__ int LaneRow(int lane, int) { return lane & 15; }
__device__ __forceinline__ TokenPart LoadTokens(const f16* first, int stride, int lane) {
  TokenPart b;
  __builtin_memcpy(&b, first + (lane & 15) * stride, 32);
  return b;
}
/// The row and the token of sum k of a lane.
__device__ __forceinline__ int SumOfRow(int lane, int k) { return (lane >> 4) + 2 * k; }
__device__ __forceinline__ int SumOfToken(int lane, int) { return lane & 15; }
// Written as assembly: through the builtin, gfx1151's 16-bit lowering rebuilt the decoded operand before
// every instruction.
__device__ __forceinline__ void MatrixMultiply(v8f& acc, const WeightPart& a, const TokenPart& b) {
  using u32x8 = __attribute__((__vector_size__(32))) std::uint32_t;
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
  std::uint32_t v[4];
};
__device__ __forceinline__ int LaneRow(int lane, int k) { return (lane >> 2) + 8 * k; }
__device__ __forceinline__ TokenPart LoadTokens(const f16* first, int stride, int lane) {
  const f16* p = first + (lane >> 2) * stride + 2 * (lane & 3);
  const auto at = [&](int i) { return *reinterpret_cast<const std::uint32_t*>(p + i); };
  return {{at(0), at(8), at(8 * stride), at(8 * stride + 8)}};
}
__device__ __forceinline__ int SumOfRow(int lane, int k) { return (lane >> 2) + 8 * (k >> 1 & 1); }
__device__ __forceinline__ int SumOfToken(int lane, int k) { return 2 * (lane & 3) + (k & 1) + 8 * (k >> 2); }
__device__ __forceinline__ void MatrixMultiply(v8f& acc, const WeightPart& a, const TokenPart& b) {
  const auto bits = [](half2_t h) { return *reinterpret_cast<const std::uint32_t*>(&h); };
  const std::uint32_t a0 = bits(a.v[0]), a1 = bits(a.v[1]), a2 = bits(a.v[2]), a3 = bits(a.v[3]);
#pragma unroll
  for (int n = 0; n < 2; ++n)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[4 * n]), "+f"(acc[4 * n + 1]), "+f"(acc[4 * n + 2]), "+f"(acc[4 * n + 3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.v[2 * n]), "r"(b.v[2 * n + 1]));
}

#endif

}  // namespace gufo::models::qwen4exp::rocm
