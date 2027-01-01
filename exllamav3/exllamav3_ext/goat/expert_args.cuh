// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// What the expert kernels (rtc_kernels/goat_experts.cuh) share with their launchers (moe_experts.cpp)

struct rtc_half;

namespace goat
{

// GGUF tensor types of this project's formats: a code in the low byte and a
// subcode in the high byte, whose high nibble is the bits per value and whose
// low nibble is the log2 of the weights per group.
constexpr unsigned kGoatStream = 128;  ///< Goat in slabs.

/// The bits per value of type `id`.
constexpr unsigned FormatBits(unsigned id) { return id >> 12; }

/// Weights per group of a Goat format (3 or 4 bits, groups of 2^5 to 2^7
/// weights), or zero for another id.
constexpr unsigned GoatGroup(unsigned id) {
  const unsigned group = id >> 8 & 0xF, bits = FormatBits(id);
  const bool goat = (id & 0xFF) == kGoatStream && (bits == 3 || bits == 4) && group >= 5 && group <= 7;
  return goat ? 1u << group : 0;
}

/// Routed experts in the Goat formats (rtc_goat_format.cuh), for a batch of tokens: one launch for gate and
/// up of every selected expert, one for down with the weighted combine and the
/// gated shared expert. Each expert is one slab, as the files hold them. Ids
/// and weights are read on the device.
struct I4rExpertArgs {
  const unsigned char* gate;  ///< [n_experts] slabs of [ff][hidden]
  const unsigned char* up;    ///< [n_experts] slabs of [ff][hidden]
  const unsigned char* down;  ///< [n_experts] slabs of [hidden][ff]
  unsigned n_experts;
  /// The rotation's sign vectors.
  const rtc_half* su_experts;  ///< [hidden]
  const rtc_half* sv_gate;     ///< [ff]
  const rtc_half* sv_up;       ///< [ff]
  const rtc_half* su_down;     ///< [ff]
  const rtc_half* sv_down;     ///< [hidden]
  const rtc_half* x_half;      ///< [n_tokens][hidden]
  const int* ids;   ///< [n_tokens][used]
  const float* weights;      ///< [n_tokens][used]
  const rtc_half* shared_half; ///< [n_tokens][hidden]
  const float* shared_gate;  ///< pre-sigmoid, token t at t * stride
  unsigned shared_gate_stride;
  float* gate_part;         ///< [n_tokens * used][ff]
  float* out;               ///< [n_tokens][hidden]
  rtc_half* out_half{nullptr};  ///< F16 out for prompt passes, instead of it
  unsigned hidden;
  unsigned ff;
  unsigned used;
  unsigned n_tokens;
  /// More scratch of prompt passes (I4rPromptBatch).
  rtc_half* down_part;            ///< [n_tokens * used][hidden]
  int* group_offsets;  ///< [n_experts + 1]
  int* group_cursor;   ///< [n_experts]
  int* group_slots;    ///< [n_tokens * used]
  int2* group_items;            ///< [I4rPromptItems(slots, n_experts)]
  int* group_n_items;  ///< [1]
  rtc_half* xr;                   ///< [n_tokens][hidden]
  /// Streamed experts (GoatExpertStore): device [n_experts] tables of
  /// each expert's slab; null: expert e's slab is at base + e * slab bytes.
  const unsigned char* const* gate_table{nullptr};
  const unsigned char* const* up_table{nullptr};
  const unsigned char* const* down_table{nullptr};
  /// The GGUF types of gate and up, and of down (GoatGroup).
  unsigned gate_type{0};
  unsigned down_type{0};
};

/// Batches wider than a decode step take the prompt-pass kernels.
constexpr bool I4rPromptBatch(unsigned n_tokens) {
  return n_tokens > 8;
}
/// Most prompt-pass work items a batch of `slots` can list.
constexpr unsigned I4rPromptItems(unsigned slots,
                                                     unsigned n_experts) {
  return n_experts + (slots + 63) / 64;
}

constexpr int kWave = 32;
constexpr int kThreads = 256;  // prompt passes
constexpr int kGateUpThreads = 256;
constexpr int kDownThreads = 512;
constexpr int kDownGroup = 8;
constexpr int kTileRows = 256;
constexpr unsigned kWideTileTokens = 4096;  // passes that take 128

/// Experts of a token, at most, in the models whose rows have nb blocks: 8 in
/// Qwen4 (16, and 4 for down), 10 in Flash-Next (20 and 5).
constexpr int MaxDecodeUsed(int nb) { return nb % 5 == 0 ? 10 : 8; }

/// Shared memory of the decode kernels.
constexpr unsigned GateUpSharedBytes(int nb, unsigned n_tokens) {
  return n_tokens * (nb * (128 * 2 + 4 * 4) + 256 * 4) + 3 * 128 * 2;
}
constexpr unsigned DownSharedBytes(int nb, unsigned n_slots) {
  return 2 * kDownGroup * nb * (128 * 2 + 4 * 4) + n_slots * 128 * 4;
}

}  // namespace goat
