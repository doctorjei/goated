// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <cstdint>

#include "device.cuh"

namespace goat {

// Blocks of 128 four-bit codes in 64 bytes: byte b holds value b in its low
// nibble and value 64 + b in its high one. A code c counts as c - 8. Four
// lanes share a block, a quarter of 16 bytes each.

using u32x4 = Vec<std::uint32_t, 4>;
using v16h = Vec<f16, 16>;

#if defined(USE_ROCM)
// Sixteen f16 weights of one row: the low nibbles of a 16-byte quarter
// (values 16q..) or the high ones (64 + 16q..), times the block scale plus
// a bias on each weight, for codes that count as c - kCenter.
template<int kCenter = 8>
__device__ __forceinline__ v16h DecodeK16(u32x4 c, bool high, half2_t scale,
                                          half2_t offset) {
  const half2_t bias = AsHalf2(0x64006400u + kCenter * 0x10001u);
  v16h f;
  half2_t* h = reinterpret_cast<half2_t*>(&f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t t = (high ? (c[k] >> 4) : c[k]) & 0x0F0F0F0Fu;
    h[2 * k] = __builtin_elementwise_fma(
        AsHalf2(__builtin_amdgcn_perm(0x64646464u, t, 0x04010400u)) - bias,
        scale, offset);
    h[2 * k + 1] = __builtin_elementwise_fma(
        AsHalf2(__builtin_amdgcn_perm(0x64646464u, t, 0x04030402u)) - bias,
        scale, offset);
  }
  return f;
}
#endif

}  // namespace goat

