#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_GOAT_EXPERT_FORMAT_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_GOAT_EXPERT_FORMAT_HIP_HPP_

#include "goat_format.hpp"
#include "nibble_blocks.cuh"

namespace gufo::models::qwen4exp::rocm {

/// A word or vector of codes, kept out of the caches with kNontemporal.
template<bool kNontemporal, class T>
__device__ __forceinline__ T LoadCodes(Global<T>* p) {
  if constexpr (kNontemporal)
    return LoadUncached<T>(p);
  else
    return *p;
}

/// The codes of a quarter of a block as stored, and as the nibbles that
/// nibble_blocks.hip.hpp takes.
template<int kBits>
struct GoatCodes;

template<>
struct GoatCodes<4> {
  u32x4 w;
  template<bool kNontemporal>
  __device__ __forceinline__ void Load(Global<std::uint8_t>* p) {
    w = LoadCodes<kNontemporal>(reinterpret_cast<Global<u32x4>*>(p));
  }
  __device__ __forceinline__ void Repeat() { GOAT_KEEP(w); }
  __device__ __forceinline__ u32x4 Nibbles() const { return w; }
};

// The top bits of the three words' nibbles are the fourth word's three bits.
template<>
struct GoatCodes<3> {
  std::uint32_t w[3];
  template<bool kNontemporal>
  __device__ __forceinline__ void Load(Global<std::uint8_t>* p) {
    const auto* words = reinterpret_cast<Global<std::uint32_t>*>(p);
#pragma unroll
    for (int j = 0; j < 3; ++j)
      w[j] = LoadCodes<kNontemporal>(words + j);
  }
  __device__ __forceinline__ void Repeat() {
    GOAT_KEEP(w[0]);
    GOAT_KEEP(w[1]);
    GOAT_KEEP(w[2]);
  }
  __device__ __forceinline__ u32x4 Nibbles() const {
    constexpr std::uint32_t kLow = 0x77777777u;
    return {w[0] & kLow, w[1] & kLow, w[2] & kLow,
            (w[0] >> 3 & 0x11111111u) | (w[1] >> 2 & 0x22222222u) |
                (w[2] >> 1 & 0x44444444u)};
  }
};

/// The constants that unpack nibbles, in scalar registers for a whole kernel:
/// as literals each would lengthen every instruction that has one.
struct NibbleOperands {
  std::uint32_t mask, one, middle;
  __device__ __forceinline__ explicit NibbleOperands(std::uint32_t center)
      : mask(0x000F000Fu),
        one(0x64006400u),
        middle(0x64006400u + center * 0x10001u) {
    GOAT_SCALAR(mask);
    GOAT_SCALAR(one);
    GOAT_SCALAR(middle);
  }
};

/// Goat experts (goat_format.hpp) for the kernels of i4r_experts.hip.cpp (the
/// interface is in expert_formats.hip.hpp). With g and o a group's gain and
/// offset times their masters, a weight is g * (code - c) + (c g - o), c the
/// middle code: a scale for the centered code, and a bias, which a dot product
/// applies to the group's input sum.
template<std::uint32_t kId>
struct Goat {
  static constexpr std::uint32_t kType = kId;
  static constexpr bool kRotated = true;
  static constexpr bool kInputSums = true;
  static constexpr int kBits = quant::FormatBits(kId);
  static constexpr int kCenter = 1 << (kBits - 1);
  static constexpr int kQuarter = 4 * kBits;  // bytes of 32 codes
  static constexpr int kGroup = quant::GoatGroup(kId);
  static constexpr int kGroups = 128 / kGroup;  // a block

  /// What Open takes besides weights, for a whole kernel.
  struct Operands : NibbleOperands {
    __device__ __forceinline__ Operands() : NibbleOperands(kCenter) {}
  };

  template<int NB>
  struct Row {
    Global<std::uint8_t>* codes;
    Global<std::uint8_t>* pairs;
    Global<f16>* masters;
    static constexpr quant::GoatLayout kLayout{
        .bits = kBits, .group = kGroup, .cols = NB * 128};
    /// Bytes of an expert's matrix of `rows` rows.
    __device__ static __forceinline__ std::size_t SlabBytes(
        std::uint32_t rows) {
      constexpr quant::GoatLayout layout = kLayout;  // nvcc: no static members
      return rows * layout.RowBytes();
    }
    __device__ Row(const std::uint8_t* base, const std::uint8_t* const* table,
                   std::uint32_t rows, int expert, int row)
        : Row(table != nullptr
                  ? table[expert]
                  : base + static_cast<std::size_t>(expert) * SlabBytes(rows),
              rows, row) {}
    __device__ __forceinline__ Row(const std::uint8_t* matrix,
                                   std::uint32_t rows, int row) {
      constexpr quant::GoatLayout layout = kLayout;
      // 32-bit offsets, which loads take besides the slab's address.
      const auto* slab = (Global<std::uint8_t>*)matrix;
      const auto r = static_cast<std::size_t>(row);
      codes = slab + static_cast<std::uint32_t>(layout.Codes(r));
      pairs = slab + static_cast<std::uint32_t>(layout.Pairs(rows, r));
      masters = reinterpret_cast<Global<f16>*>(
          slab + static_cast<std::uint32_t>(layout.Masters(rows, r)));
    }
    /// Loads that a kernel issues when no row is left: every lane reads the
    /// same first bytes of `any`, at least a row's codes long.
    __device__ __forceinline__ explicit Row(const void* any)
        : codes((Global<std::uint8_t>*)any),
          pairs(codes),
          masters(reinterpret_cast<Global<f16>*>(codes)) {}
    // Scale and bias of group g of block b.
    __device__ __forceinline__ void Load(int b, int g, float& scale,
                                         float& bias) const {
      const int i = b * kGroups + g;
      Global<std::uint8_t>* p = pairs + quant::GoatLayout::Pair(i);
      const std::uint32_t pair =
          (i & 1) != 0 ? (p[1] >> 4) | (std::uint32_t{p[2]} << 4)
                       : p[0] | ((std::uint32_t{p[1]} & 0xFu) << 8);
      Global<f16>* m = masters + quant::GoatLayout::Master(b) / 2;
      scale = static_cast<float>(m[0]) * static_cast<float>(pair & 63u);
      bias = kCenter * scale -
             static_cast<float>(m[1]) * static_cast<float>(pair >> 6);
    }
  };

  // The lane needs the scales of its two quarters of every block, and the bias
  // of values 32q.. to 32q + 31.
  // The mask in the constructor keeps q's range known to the compiler; without
  // it, choosing the groups takes more registers and decode is 15% slower.
  template<int NB>
  struct Lane {
    float lo[NB], hi[NB], bias[NB];
    GoatCodes<kBits> c[NB];
    int q;
    __device__ __forceinline__ Lane(const Row<NB>& w, int quarter)
        : q(quarter & 3) {
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        float unused;
        w.Load(b, 16 * q / kGroup, lo[b], unused);
        w.Load(b, (64 + 16 * q) / kGroup, hi[b], unused);
        w.Load(b, 32 * q / kGroup, unused, bias[b]);
      }
#pragma unroll
      for (int b = 0; b < NB; ++b)
        c[b].template Load<true>(w.codes + b * (4 * kQuarter) + q * kQuarter);
    }
    __device__ __forceinline__ void Repeat() {
#pragma unroll
      for (int b = 0; b < NB; ++b)
        c[b].Repeat();
    }
    __device__ __forceinline__ float Dot(const f16* xs,
                                         const float* sums) const {
      float acc = 0.0f;
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        acc +=
            DotQuarter2<kCenter>(c[b].Nibbles(), xs + b * 128, q, lo[b], hi[b]);
        acc = fmaf(sums[4 * b + q], bias[b], acc);
      }
      return acc;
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
    using Codes = Vec<std::uint32_t, kPart * kBits>;
    // From eight words on, the compiler indexes registers; of fewer it would
    // compare its way through all.
    using Pairs = Vec<std::uint32_t, (kPairWords < 8 ? 8 : kPairWords)>;
    using Masters = Vec<std::uint32_t, kMasterWords>;
    Codes codes[kParts];
    Pairs pairs;
    Masters masters;

    struct __attribute__((packed)) Word {  // at any byte
      std::uint32_t w;
    };

    __device__ __forceinline__ void LoadCodes(const Row<NB>& w, int b, int q) {
      GoatCodes<kBits> c;
      c.template Load<true>(w.codes + b * (4 * kQuarter) + q * kQuarter);
#pragma unroll
      for (int i = 0; i < kBits; ++i)
        codes[b / kPart][b % kPart * kBits + i] = c.w[i];
    }
    __device__ __forceinline__ void LoadScales(const Row<NB>& w) {
      const auto* p = reinterpret_cast<Global<Word>*>(w.pairs);
      const auto* m = reinterpret_cast<Global<std::uint32_t>*>(w.masters);
#pragma unroll
      for (int i = 0; i < kPairWords; ++i)
        pairs[i] = p[i].w;
#pragma unroll
      for (int i = 0; i < kMasterWords; ++i)
        masters[i] = m[i];
    }
    /// The whole row, in the order that a loop over its blocks needs it.
    __device__ __forceinline__ void Load(const Row<NB>& w, int q) {
      LoadScales(w);
      GOAT_ORDER();  // the codes of a block come last
#pragma unroll
      for (int b = 0; b < NB; ++b)
        LoadCodes(w, b, q);
    }
    /// The next row's part, after the last use of block b, where blocks are not
    /// a loop. Codes come 128 bytes at a time: past the caches, half a line
    /// costs as much memory traffic as a line.
    __device__ __forceinline__ void Replace(const Row<NB>& w, int b, int q) {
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
    __device__ __forceinline__ void Await(int b) {
      std::uint32_t c[kBits];
#pragma unroll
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
    __device__ __forceinline__ void NextPart() {
#pragma unroll
      for (int i = 1; i < kParts; ++i)
        codes[i - 1] = codes[i];
    }
    /// The codes of block b, one of the current part.
    __device__ __forceinline__ u32x4 Nibbles(int b) const {
      GoatCodes<kBits> c;
#pragma unroll
      for (int i = 0; i < kBits; ++i)
        c.w[i] = codes[0][b % kPart * kBits + i];
      return c.Nibbles();
    }
    /// Gains and offsets of block b from bit 0, 12 bits a group.
    __device__ __forceinline__ std::uint64_t BlockPairs(int b) const {
      const int bit = b * kGroups * 12, i = bit / 32;
      const std::uint32_t low = pairs[i];
      const std::uint32_t high = pairs[min(i + 1, kPairWords - 1)];
      if constexpr (kGroups == 4)  // 48 bits
        return (std::uint64_t{high} << 32 | low) >> bit % 32;
      return ShiftPair(high, low, bit % 32);
    }
  };

  /// A quarter of a block unpacked: its codes less the middle one, and its
  /// scales.
  struct Open {
    half2_t lo[8], hi[8];
    float lo_scale, hi_scale, bias;

    template<int NB>
    __device__ __forceinline__ Open(const Quarter<NB>& p, int b, int q,
                                    const NibbleOperands& k) {
      const u32x4 w = p.Nibbles(b);
#pragma unroll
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
      const std::uint32_t m = p.masters[b / 2];
      const float gain = Half(m), offset = Half(m >> 16);
      const std::uint64_t pairs = p.BlockPairs(b);
      const auto pair = [&](int group) {
        if constexpr (kGroups == 4)
          return static_cast<std::uint32_t>(pairs >> 12 * group);
        return static_cast<std::uint32_t>(pairs) >> 12 * group;
      };
      lo_scale = gain * static_cast<float>(pair(16 * q / kGroup) & 63u);
      hi_scale = gain * static_cast<float>(pair((64 + 16 * q) / kGroup) & 63u);
      const std::uint32_t own = pair(32 * q / kGroup);
      bias = kCenter * (gain * static_cast<float>(own & 63u)) -
             offset * static_cast<float>(own >> 6 & 63u);
    }
    /// acc plus the quarter's share of row * input; xs and sums are the
    /// block's.
    __device__ __forceinline__ float Dot(const f16* xs, const float* sums,
                                         int q, float acc) const {
      const half2_t* x = reinterpret_cast<const half2_t*>(xs + 16 * q);
      const half2_t* y = reinterpret_cast<const half2_t*>(xs + 64 + 16 * q);
      float l = 0.0f, h = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        l = Dot2(lo[i], x[i], l);
        h = Dot2(hi[i], y[i], h);
      }
      acc += fmaf(l, lo_scale, h * hi_scale);
      return fmaf(sums[q], bias, acc);
    }

  private:
    __device__ static __forceinline__ float Half(std::uint32_t bits) {
      return __half2float(
          __builtin_bit_cast(__half, static_cast<std::uint16_t>(bits)));
    }
  };

#if defined(USE_ROCM)
  struct Block {
    u32x4 c[4];
    half2_t scale[kGroups], bias[kGroups];
    template<int NB>
    __device__ __forceinline__ void Load(const Row<NB>& w, int b) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        GoatCodes<kBits> codes;
        codes.template Load<false>(w.codes + b * (4 * kQuarter) + q * kQuarter);
        c[q] = codes.Nibbles();
      }
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        float s, o;
        w.Load(b, g, s, o);
        const auto sh = static_cast<f16>(s);
        const auto oh = static_cast<f16>(o);
        scale[g] = half2_t{sh, sh};
        bias[g] = half2_t{oh, oh};
      }
    }
    __device__ __forceinline__ v16h Weights(int q, int part) const {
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
    std::uint32_t c[4];
    half2_t scale[kGroups], bias[kGroups];
    template<int NB>
    __device__ __forceinline__ void Load(const Row<NB>& w, int b) {
      const int at = threadIdx.x & 3;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        GoatCodes<kBits> codes;
        codes.template Load<false>(w.codes + b * (4 * kQuarter) + q * kQuarter);
        const u32x4 n = codes.Nibbles();
        const std::uint32_t lo = (at & 2) != 0 ? n.y : n.x;
        const std::uint32_t hi = (at & 2) != 0 ? n.w : n.z;
        c[q] = __byte_perm(lo, hi, (at & 1) != 0 ? 0x7632u : 0x5410u);
      }
#pragma unroll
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
    __device__ __forceinline__ void Weights(int q, int part, half2_t& first, half2_t& second) const {
      const bool high = part >= 4;
      const int l = q * 16 / kGroup, h = l + kGroups / 2;
      const half2_t s = high ? scale[h] : scale[l], o = high ? bias[h] : bias[l];
      const half2_t middle = AsHalf2(0x64006400u + kCenter * 0x10001u);
      const std::uint32_t t = (high ? c[q] >> 4 : c[q]) & 0x0F0F0F0Fu;
      const auto open = [&](std::uint32_t pair) {
        return half2_t(__hfma2((AsHalf2(pair | 0x64006400u) - middle).v, s.v, o.v));
      };
      first = open((t & 0xFFu) | (t & 0xFF00u) << 8);
      second = open((t >> 16 & 0xFFu) | (t >> 8 & 0xFF0000u));
    }
  };
#endif
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_GOAT_EXPERT_FORMAT_HIP_HPP_
