// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <cstdint>

namespace goat::quant {

// GGUF tensor types of this project's formats: a code in the low byte and a
// subcode in the high byte, whose high nibble is the bits per value and whose
// low nibble is the log2 of the weights per group (0 without groups).
inline constexpr std::uint32_t kGoatStream = 128;  ///< Goat in slabs.

[[nodiscard]] constexpr std::uint32_t FormatId(
    std::uint32_t code, std::uint32_t bits,
    std::uint32_t log2_group = 0) noexcept {
  return code | log2_group << 8 | bits << 12;
}

/// The bits per value of type `id`.
[[nodiscard]] constexpr std::uint32_t FormatBits(std::uint32_t id) noexcept {
  return id >> 12;
}

}  // namespace goat::quant

