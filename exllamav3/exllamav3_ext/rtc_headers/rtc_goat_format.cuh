// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include "rtc_goat_device.cuh"
#include "goat/expert_args.cuh"

namespace goat
{

// The formats the expert kernels (goat_experts.cuh) run. A kernel is
// a template over a format and knows nothing else about it; a new format is a
// struct with the members below. All decode at
// compile time: a kernel is built per format.
//
//   kType              the GGUF tensor type
//   Row<NB>            row `row` of expert `expert`, NB blocks of 128 weights
//   Block              one block of a row, decoded as it is used
//     Load(row, b)
//     Weights(q, part) f16 weights 16 part.. of the block, where q = part % 4
//                      is a compile-time constant
//
//   Row<NB>::SlabBytes(rows)      bytes of an expert's matrix
//   Row<NB>(matrix, rows, row)    a row of the matrix at `matrix`
//   Quarter<NB>        quarter q of a row as stored, in registers that a loop
//                      can index: kParts parts of kPart blocks
//     Load(row, q)     requests all of it
//     Replace(row, b, q), Await(b)
//                      the same block by block, where blocks are unrolled:
//                      registers take the next row's after their last use, and
//                      a block's are waited for before they are used
//     NextPart()       on to the next kPart blocks
//   Operands           what Open takes besides weights, once per kernel
//   Open(quarter, b, q, operands)
//                      quarter q of block b, unpacked
//     Dot(xs, sums, q, acc)
//                      acc plus its part of row * input. xs is the block of the
//                      rotated input, as StageFours leaves it, sums[j] the sum
//                      of its values 32 j..
//
// Kernels share a format's members. Where a measurement shows that one kernel
// needs its own, derive from the format, replace that member and launch the
// kernel with the derived struct; the format and the other kernels stay as is.

// Goat (Gain-Offset-Angle Tensor): 4-bit or 3-bit codes with a 6-bit gain and
// a 6-bit offset per group of 2^n weights, in slabs of one matrix each. For a
// matrix of R rows of K weights (K and R multiples of 128), row by row:
//
//   4-bit codes       R * K / 2 bytes; per 128 weights, byte b holds weight b
//                     in its low nibble and weight 64 + b in its high nibble
//   or 3-bit codes    R * K * 3 / 8 bytes: the bytes above, but of every 16
//                     only the first 12, whose nibbles have room for one more
//                     bit. Bit j of the nibbles in the last four is the top
//                     bit of those in the j-th four
//   gains, offsets    12 bits per group, gain | offset << 6; two groups in
//                     3 bytes, the first in the low bits; a row with an odd
//                     number of groups leaves the last 12 bits unused
//   masters           per 256 weights an f16 gain and an f16 offset; the last
//                     128 of a row that is no multiple of 256 have their own
//
// A code c stands for m = master_gain * gain * c - master_offset * offset, an
// entry of the matrix M. The weights are W = diag(sv) * Hn * M * Hn * diag(su),
// Hn the orthonormal 128-point Sylvester-Hadamard matrix applied blockwise,
// su and sv sign vectors.
//
// Goat<bits>s<n> is any of these; the decoder and the kernels take the bits
// and the group from its id.

/// Where the parts of such a matrix are, in bytes. The kernels read by it, and
/// so are the golden blocks laid out that the decoder must match.
struct GoatLayout {
  u64 bits;
  u64 group;
  u64 cols;

  RTC_INLINE constexpr u64 RowCodes() const {
    return cols / 8 * bits;
  }
  RTC_INLINE constexpr u64 RowPairs() const {
    return (cols / group + 1) / 2 * 3;
  }
  RTC_INLINE constexpr u64 RowMasters() const {
    return (cols + 255) / 256 * 4;
  }
  RTC_INLINE constexpr u64 RowBytes() const {
    return RowCodes() + RowPairs() + RowMasters();
  }

  /// Row `row` of each part, from the start of a matrix of `rows` rows.
  RTC_INLINE constexpr u64 Codes(u64 row) const {
    return row * RowCodes();
  }
  RTC_INLINE constexpr u64 Pairs(u64 rows,
                                            u64 row) const {
    return rows * RowCodes() + row * RowPairs();
  }
  RTC_INLINE constexpr u64 Masters(u64 rows,
                                              u64 row) const {
    return rows * (RowCodes() + RowPairs()) + row * RowMasters();
  }

  /// In a row's part: the three bytes with group g, and the masters of the
  /// block of 128 weights b.
  RTC_INLINE static constexpr int Pair(int g) { return g / 2 * 3; }
  RTC_INLINE static constexpr int Master(int b) { return b / 2 * 4; }
};

// Blocks of 128 four-bit codes in 64 bytes: byte b holds value b in its low
// nibble and value 64 + b in its high one. A code c counts as c - 8. Four
// lanes share a block, a quarter of 16 bytes each.

using u32x4 = Vec<u32, 4>;
using v16h = Vec<f16, 16>;

#if RTC_ROCM
// Sixteen f16 weights of one row: the low nibbles of a 16-byte quarter
// (values 16q..) or the high ones (64 + 16q..), times the block scale plus
// a bias on each weight, for codes that count as c - kCenter.
template<int kCenter = 8>
RTC_INLINE v16h DecodeK16(u32x4 c, bool high, half2_t scale,
                                          half2_t offset) {
  const half2_t bias = AsHalf2(0x64006400u + kCenter * 0x10001u);
  v16h f;
  half2_t* h = reinterpret_cast<half2_t*>(&f);
RTC_UNROLL
  for (int k = 0; k < 4; ++k) {
    const u32 t = (high ? (c[k] >> 4) : c[k]) & 0x0F0F0F0Fu;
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

/// A word or vector of codes, kept out of the caches with kNontemporal.
template<bool kNontemporal, class T>
RTC_INLINE T LoadCodes(Global<T>* p) {
  if constexpr (kNontemporal)
    return LoadUncached<T>(p);
  else
    return *p;
}

/// The codes of a quarter of a block as stored, and as the nibbles that
/// DecodeK16 takes.
template<int kBits>
struct GoatCodes;

template<>
struct GoatCodes<4> {
  u32x4 w;
  template<bool kNontemporal>
  RTC_INLINE void Load(Global<u8>* p) {
    w = LoadCodes<kNontemporal>(reinterpret_cast<Global<u32x4>*>(p));
  }
  RTC_INLINE void Repeat() { GOAT_KEEP(w); }
  RTC_INLINE u32x4 Nibbles() const { return w; }
};

// The top bits of the three words' nibbles are the fourth word's three bits.
template<>
struct GoatCodes<3> {
  u32 w[3];
  template<bool kNontemporal>
  RTC_INLINE void Load(Global<u8>* p) {
    const auto* words = reinterpret_cast<Global<u32>*>(p);
RTC_UNROLL
    for (int j = 0; j < 3; ++j)
      w[j] = LoadCodes<kNontemporal>(words + j);
  }
  RTC_INLINE void Repeat() {
    GOAT_KEEP(w[0]);
    GOAT_KEEP(w[1]);
    GOAT_KEEP(w[2]);
  }
  RTC_INLINE u32x4 Nibbles() const {
    constexpr u32 kLow = 0x77777777u;
    return {w[0] & kLow, w[1] & kLow, w[2] & kLow,
            (w[0] >> 3 & 0x11111111u) | (w[1] >> 2 & 0x22222222u) |
                (w[2] >> 1 & 0x44444444u)};
  }
};

/// The constants that unpack nibbles, in scalar registers for a whole kernel:
/// as literals each would lengthen every instruction that has one.
struct NibbleOperands {
  u32 mask, one, middle;
  RTC_INLINE explicit NibbleOperands(u32 center)
      : mask(0x000F000Fu),
        one(0x64006400u),
        middle(0x64006400u + center * 0x10001u) {
    GOAT_SCALAR(mask);
    GOAT_SCALAR(one);
    GOAT_SCALAR(middle);
  }
};

/// Goat experts (above) for the kernels of goat_experts.cuh (the
/// interface is above). With g and o a group's gain and
/// offset times their masters, a weight is g * (code - c) + (c g - o), c the
/// middle code: a scale for the centered code, and a bias, which a dot product
/// applies to the group's input sum.
template<u32 kId>
struct Goat {
  static constexpr u32 kType = kId;
  static constexpr int kBits = FormatBits(kId);
  static constexpr int kCenter = 1 << (kBits - 1);
  static constexpr int kQuarter = 4 * kBits;  // bytes of 32 codes
  static constexpr int kGroup = GoatGroup(kId);
  static constexpr int kGroups = 128 / kGroup;  // a block

  /// What Open takes besides weights, for a whole kernel.
  struct Operands : NibbleOperands {
    RTC_INLINE Operands() : NibbleOperands(kCenter) {}
  };

  template<int NB>
  struct Row {
    Global<u8>* codes;
    Global<u8>* pairs;
    Global<f16>* masters;
    static constexpr GoatLayout kLayout{kBits, kGroup, NB * 128};
    /// Bytes of an expert's matrix of `rows` rows.
    __device__ static __forceinline__ u64 SlabBytes(
        u32 rows) {
      constexpr GoatLayout layout = kLayout;  // nvcc: no static members
      return rows * layout.RowBytes();
    }
    __device__ Row(const u8* base, const u8* const* table,
                   u32 rows, int expert, int row)
        : Row(table != nullptr
                  ? table[expert]
                  : base + static_cast<u64>(expert) * SlabBytes(rows),
              rows, row) {}
    RTC_INLINE Row(const u8* matrix,
                                   u32 rows, int row) {
      constexpr GoatLayout layout = kLayout;
      // 32-bit offsets, which loads take besides the slab's address.
      const auto* slab = (Global<u8>*)matrix;
      const auto r = static_cast<u64>(row);
      codes = slab + static_cast<u32>(layout.Codes(r));
      pairs = slab + static_cast<u32>(layout.Pairs(rows, r));
      masters = reinterpret_cast<Global<f16>*>(
          slab + static_cast<u32>(layout.Masters(rows, r)));
    }
    /// Loads that a kernel issues when no row is left: every lane reads the
    /// same first bytes of `any`, at least a row's codes long.
    RTC_INLINE explicit Row(const void* any)
        : codes((Global<u8>*)any),
          pairs(codes),
          masters(reinterpret_cast<Global<f16>*>(codes)) {}
    // Scale and bias of group g of block b.
    RTC_INLINE void Load(int b, int g, float& scale,
                                         float& bias) const {
      const int i = b * kGroups + g;
      Global<u8>* p = pairs + GoatLayout::Pair(i);
      const u32 pair =
          (i & 1) != 0 ? (p[1] >> 4) | (u32{p[2]} << 4)
                       : p[0] | ((u32{p[1]} & 0xFu) << 8);
      Global<f16>* m = masters + GoatLayout::Master(b) / 2;
      scale = static_cast<float>(m[0]) * static_cast<float>(pair & 63u);
      bias = kCenter * scale -
             static_cast<float>(m[1]) * static_cast<float>(pair >> 6);
    }
  };

  /// A quarter row in registers, as stored, for a loop over its blocks: the
  /// codes, kPart blocks to a vector, and the row's gains, offsets and masters.
  /// Vectors, because the compiler puts arrays that it sees indexed into
  /// scratch.
  template<int NB>
  struct Quarter {
    static constexpr int kPart = NB < 8 ? NB : 8;
    static constexpr int kParts = (NB + kPart - 1) / kPart;
    static constexpr int kPairWords = (NB * kGroups * 12 + 31) / 32;
    static constexpr int kMasterWords = (NB + 1) / 2;
    using Codes = Vec<u32, kPart * kBits>;
    // From eight words on, the compiler indexes registers; of fewer it would
    // compare its way through all.
    using Pairs = Vec<u32, (kPairWords < 8 ? 8 : kPairWords)>;
    using Masters = Vec<u32, kMasterWords>;
    Codes codes[kParts];
    Pairs pairs;
    Masters masters;

    RTC_INLINE void LoadCodes(const Row<NB>& w, int b, int q) {
      GoatCodes<kBits> c;
      c.template Load<true>(w.codes + b * (4 * kQuarter) + q * kQuarter);
RTC_UNROLL
      for (int i = 0; i < kBits; ++i)
        codes[b / kPart][b % kPart * kBits + i] = c.w[i];
    }
    // Uncached like the codes: the last-level cache has weights read ahead.
    RTC_INLINE void LoadScales(const Row<NB>& w) {
      const auto* m = reinterpret_cast<Global<u32>*>(w.masters);
RTC_UNROLL
      for (int i = 0; i < kPairWords; ++i)
        pairs[i] = LoadUncachedWord(w.pairs + 4 * i);
RTC_UNROLL
      for (int i = 0; i < kMasterWords; ++i)
        masters[i] = LoadUncached(m + i);
    }
    /// The whole row, in the order that a loop over its blocks needs it.
    RTC_INLINE void Load(const Row<NB>& w, int q) {
      LoadScales(w);
      GOAT_ORDER();  // the codes of a block come last
RTC_UNROLL
      for (int b = 0; b < NB; ++b)
        LoadCodes(w, b, q);
    }
    /// The next row's part, after the last use of block b, where blocks are not
    /// a loop. Codes come 128 bytes at a time: past the caches, half a line
    /// costs as much memory traffic as a line.
    RTC_INLINE void Replace(const Row<NB>& w, int b, int q) {
      if (b % 2 == 1)
        LoadCodes(w, b - 1, q);
      if (b % 2 == 1 || b == NB - 1)
        LoadCodes(w, b, q);
      if (b == NB - 1)
        LoadScales(w);
      GOAT_ORDER();  // keeps the loads in this order
    }
    /// Before block b is unpacked, for the same: the kernel waits for its codes
    /// here, and for no later ones.
    RTC_INLINE void Await(int b) {
      u32 c[kBits];
RTC_UNROLL
      for (int i = 0; i < kBits; ++i) {
        c[i] = codes[b / kPart][b % kPart * kBits + i];
        GOAT_KEEP(c[i]);
        codes[b / kPart][b % kPart * kBits + i] = c[i];
      }
      if (b == 0)
        {
        GOAT_KEEP(pairs);
        GOAT_KEEP(masters);
      }
    }
    /// On to the next kPart blocks, whose codes must have come.
    RTC_INLINE void NextPart() {
RTC_UNROLL
      for (int i = 1; i < kParts; ++i)
        codes[i - 1] = codes[i];
    }
    /// The codes of block b, one of the current part.
    RTC_INLINE u32x4 Nibbles(int b) const {
      GoatCodes<kBits> c;
RTC_UNROLL
      for (int i = 0; i < kBits; ++i)
        c.w[i] = codes[0][b % kPart * kBits + i];
      return c.Nibbles();
    }
    /// Gains and offsets of block b from bit 0, 12 bits a group.
    RTC_INLINE u64 BlockPairs(int b) const {
      const int bit = b * kGroups * 12, i = bit / 32;
      const u32 low = pairs[i];
      const u32 high = pairs[min(i + 1, kPairWords - 1)];
      if constexpr (kGroups == 4)  // 48 bits
        return (u64{high} << 32 | low) >> bit % 32;
      return ShiftPair(high, low, bit % 32);
    }
  };

  /// A quarter of a block unpacked: its codes less the middle one, and its
  /// scales.
  struct Open {
    half2_t lo[8], hi[8];
    float lo_scale, hi_scale, bias;

    template<int NB>
    RTC_INLINE Open(const Quarter<NB>& p, int b, int q,
                                    const NibbleOperands& k) {
      const u32x4 w = p.Nibbles(b);
RTC_UNROLL
      for (int i = 0; i < 4; ++i) {
        const auto code = [&](int shift) {
          return AsHalf2(((w[i] >> shift) & k.mask) | k.one) -
                 AsHalf2(k.middle);
        };
        lo[2 * i] = code(0);
        lo[2 * i + 1] = code(8);
        hi[2 * i] = code(4);
        hi[2 * i + 1] = code(12);
      }
      const u32 m = p.masters[b / 2];
      const float gain = Half(m), offset = Half(m >> 16);
      const u64 pairs = p.BlockPairs(b);
      const auto pair = [&](int group) {
        if constexpr (kGroups == 4)
          return static_cast<u32>(pairs >> 12 * group);
        return static_cast<u32>(pairs) >> 12 * group;
      };
      lo_scale = gain * static_cast<float>(pair(16 * q / kGroup) & 63u);
      hi_scale = gain * static_cast<float>(pair((64 + 16 * q) / kGroup) & 63u);
      const u32 own = pair(32 * q / kGroup);
      bias = kCenter * (gain * static_cast<float>(own & 63u)) -
             offset * static_cast<float>(own >> 6 & 63u);
    }
    /// acc plus the quarter's share of row * input; xs and sums are the
    /// block's.
    RTC_INLINE float Dot(const f16* xs, const float* sums,
                                         int q, float acc) const {
      const half2_t* x = reinterpret_cast<const half2_t*>(xs + 16 * q);
      const half2_t* y = reinterpret_cast<const half2_t*>(xs + 64 + 16 * q);
      float l = 0.0f, h = 0.0f;
RTC_UNROLL
      for (int i = 0; i < 8; ++i) {
        l = Dot2(lo[i], x[i], l);
        h = Dot2(hi[i], y[i], h);
      }
      acc += fmaf(l, lo_scale, h * hi_scale);
      return fmaf(sums[q], bias, acc);
    }

  private:
    __device__ static __forceinline__ float Half(u32 bits) {
      return rtc_h_to_f(rtc_h_from_u16(static_cast<u16>(bits)));
    }
  };

#if RTC_ROCM
  struct Block {
    u32x4 c[4];
    half2_t scale[kGroups], bias[kGroups];
    template<int NB>
    RTC_INLINE void Load(const Row<NB>& w, int b) {
RTC_UNROLL
      for (int q = 0; q < 4; ++q) {
        GoatCodes<kBits> codes;
        codes.template Load<false>(w.codes + b * (4 * kQuarter) + q * kQuarter);
        c[q] = codes.Nibbles();
      }
RTC_UNROLL
      for (int g = 0; g < kGroups; ++g) {
        float s, o;
        w.Load(b, g, s, o);
        const auto sh = static_cast<f16>(s);
        const auto oh = static_cast<f16>(o);
        scale[g] = half2_t{sh, sh};
        bias[g] = half2_t{oh, oh};
      }
    }
    RTC_INLINE v16h Weights(int q, int part) const {
      // 128-token items know the half only at run time: both halves' groups are
      // read at fixed places, since an indexed read would put them in scratch.
      const bool high = part >= 4;
      const int l = q * 16 / kGroup, h = l + kGroups / 2;
      return DecodeK16<kCenter>(c[q], high, high ? scale[h] : scale[l],
                                high ? bias[h] : bias[l]);
    }
  };
#else
  /// Of a row, what the lane feeds to MatrixMultiply: a word per quarter with bytes 2 c, 2 c + 1, 2 c + 8 and
  /// 2 c + 9 of its codes.
  struct Block {
    u32 c[4];
    half2_t scale[kGroups], bias[kGroups];
    template<int NB>
    RTC_INLINE void Load(const Row<NB>& w, int b) {
      const int at = threadIdx.x & 3;
RTC_UNROLL
      for (int q = 0; q < 4; ++q) {
        GoatCodes<kBits> codes;
        codes.template Load<false>(w.codes + b * (4 * kQuarter) + q * kQuarter);
        const u32x4 n = codes.Nibbles();
        const u32 lo = (at & 2) != 0 ? n.y : n.x;
        const u32 hi = (at & 2) != 0 ? n.w : n.z;
        c[q] = __byte_perm(lo, hi, (at & 1) != 0 ? 0x7632u : 0x5410u);
      }
RTC_UNROLL
      for (int g = 0; g < kGroups; ++g) {
        float s, o;
        w.Load(b, g, s, o);
        const auto sh = static_cast<f16>(s);
        const auto oh = static_cast<f16>(o);
        scale[g] = half2_t{sh, sh};
        bias[g] = half2_t{oh, oh};
      }
    }
    /// Values 2 c, 2 c + 1 and 2 c + 8, 2 c + 9 of the 16 that the AMD Weights gives.
    RTC_INLINE void Weights(int q, int part, half2_t& first, half2_t& second) const {
      const bool high = part >= 4;
      const int l = q * 16 / kGroup, h = l + kGroups / 2;
      const half2_t s = high ? scale[h] : scale[l], o = high ? bias[h] : bias[l];
      const half2_t middle = AsHalf2(0x64006400u + kCenter * 0x10001u);
      const u32 t = (high ? c[q] >> 4 : c[q]) & 0x0F0F0F0Fu;
      const auto open = [&](u32 pair) {
        return half2_t(rtc_h2_fma((AsHalf2(pair | 0x64006400u) - middle).v, s.v, o.v));
      };
      first = open((t & 0xFFu) | (t & 0xFF00u) << 8);
      second = open((t >> 16 & 0xFFu) | (t >> 8 & 0xFF0000u));
    }
  };
#endif
};

}  // namespace goat
