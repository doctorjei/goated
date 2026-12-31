// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <cstddef>
#include <utility>

#include "goat_expert_format.cuh"

namespace goat {

// The formats the expert kernels (moe_experts.cu) run. A kernel is
// a template over a format and knows nothing else about it; a new format is a
// struct with the members below and a case in WithExpertFormat. All decode at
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

/// Calls fn.operator()<NB, Format>() for the Goat format of type `type` and
/// `width` weights, a hidden size with kHidden, else an expert width: 2,048 and
/// 512 (Qwen4) or 2,560 and 640 (Flash-Next). False for others.
template<bool kHidden, class Fn>
bool WithExpertFormat(std::uint32_t type, std::uint32_t width, Fn&& fn) {
  const auto entry = [&]<int NB, std::size_t I>() {
    constexpr std::uint32_t kId = quant::kGoatFormats[I];
    return type == kId && width == NB * 128 &&
           (fn.template operator()<NB, Goat<kId>>(), true);
  };
  return [&]<std::size_t... I>(std::index_sequence<I...>) {
    return ((entry.template operator()<kHidden ? 16 : 4, I>() ||
             entry.template operator()<kHidden ? 20 : 5, I>()) ||
            ...);
  }(std::make_index_sequence<quant::kGoatFormats.size()>{});
}

}  // namespace goat

