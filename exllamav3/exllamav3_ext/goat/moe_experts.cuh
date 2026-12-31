// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace goat {

/// Routed experts in the formats of expert_formats.cuh, rotated ones
/// (goat_format.hpp) included, for a batch of tokens: one launch for gate and
/// up of every selected expert, one for down with the weighted combine and the
/// gated shared expert. Each expert is one slab, as the files hold them. Ids
/// and weights are read on the device.
struct I4rExpertArgs {
  const std::uint8_t* gate;  ///< [n_experts] slabs of [ff][hidden]
  const std::uint8_t* up;    ///< [n_experts] slabs of [ff][hidden]
  const std::uint8_t* down;  ///< [n_experts] slabs of [hidden][ff]
  std::uint32_t n_experts;
  /// The rotation's sign vectors.
  const __half* su_experts;  ///< [hidden]
  const __half* sv_gate;     ///< [ff]
  const __half* sv_up;       ///< [ff]
  const __half* su_down;     ///< [ff]
  const __half* sv_down;     ///< [hidden]
  const __half* x_half;      ///< [n_tokens][hidden]
  const std::int32_t* ids;   ///< [n_tokens][used]
  const float* weights;      ///< [n_tokens][used]
  const __half* shared_half; ///< [n_tokens][hidden]
  const float* shared_gate;  ///< pre-sigmoid, token t at t * stride
  std::uint32_t shared_gate_stride;
  float* gate_part;         ///< [n_tokens * used][ff]
  float* out;               ///< [n_tokens][hidden]
  __half* out_half{nullptr};  ///< F16 out for prompt passes, instead of it
  std::uint32_t hidden;
  std::uint32_t ff;
  std::uint32_t used;
  std::uint32_t n_tokens;
  /// More scratch of prompt passes (I4rPromptBatch).
  __half* down_part;            ///< [n_tokens * used][hidden]
  std::int32_t* group_offsets;  ///< [n_experts + 1]
  std::int32_t* group_cursor;   ///< [n_experts]
  std::int32_t* group_slots;    ///< [n_tokens * used]
  int2* group_items;            ///< [I4rPromptItems(slots, n_experts)]
  std::int32_t* group_n_items;  ///< [1]
  __half* xr;                   ///< [n_tokens][hidden]
  /// Streamed experts (GoatExpertStore): device [n_experts] tables of
  /// each expert's slab; null: expert e's slab is at base + e * slab bytes.
  const std::uint8_t* const* gate_table{nullptr};
  const std::uint8_t* const* up_table{nullptr};
  const std::uint8_t* const* down_table{nullptr};
  /// The GGUF types of gate and up, and of down (expert_formats.cuh).
  std::uint32_t gate_type{0};
  std::uint32_t down_type{0};
};

/// Batches wider than a decode step take the prompt-pass kernels.
[[nodiscard]] constexpr bool I4rPromptBatch(std::uint32_t n_tokens) {
  return n_tokens > 8;
}
/// Most prompt-pass work items a batch of `slots` can list.
[[nodiscard]] constexpr std::uint32_t I4rPromptItems(std::uint32_t slots,
                                                     std::uint32_t n_experts) {
  return n_experts + (slots + 63) / 64;
}

/// Whether the kernels are built for experts of GGUF type `type`, this hidden
/// size, this expert width and `used` experts per token.
[[nodiscard]] bool ExpertsSupported(std::uint32_t type, std::uint32_t hidden,
                                    std::uint32_t ff, std::uint32_t used);
/// Leaves the down input of every slot in gate_part.
[[nodiscard]] bool I4rGateUp(const I4rExpertArgs& a, cudaStream_t stream);
/// Reads gate_part and shared_half; writes out.
[[nodiscard]] bool I4rDown(const I4rExpertArgs& a, cudaStream_t stream);

}  // namespace goat

