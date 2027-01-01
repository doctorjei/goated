// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// NVRTC / hipRTC kernel ngram_iq4_nl_rtc
//
// Rows of GGUF's IQ4_NL blocks, nine 16-bit words to 32 values: an fp16 scale, then 16 bytes with the level indices of values 0..15
// in their low nibbles and of 16..31 in their high ones. A thread to a block

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#define IQ4_NL_WORDS 9
#define IQ4_NL_THREADS 128

RTC_INLINE float iq4_nl_level(unsigned int i)
{
    // -127 -104 -83 -65 -49 -35 -22 -10, 1 13 25 38 53 69 89 113
    const unsigned long long t = (i & 8) ? 0x7159453526190d01ull : 0xf6eaddcfbfad9881ull;
    return (float) (i8) (t >> ((i & 7) * 8));
}

extern "C" __global__ __launch_bounds__(IQ4_NL_THREADS)
void ngram_iq4_nl_rtc
(
    const u16* __restrict__ rows,
    const i64* __restrict__ index,
    rtc_half* __restrict__ out,
    const i64 num_blocks,
    const int row_blocks
)
{
    const i64 i = (i64) blockIdx.x * IQ4_NL_THREADS + threadIdx.x;
    if (i >= num_blocks) return;
    const i64 row = i / row_blocks;
    const u16* q = rows + ((index ? index[row] : row) * row_blocks + i % row_blocks) * IQ4_NL_WORDS;
    rtc_half* o = out + i * 32;
    const float scale = rtc_h_to_f(*(const rtc_half*) q);
    RTC_UNROLL
    for (int w = 0; w < IQ4_NL_WORDS - 1; ++w)
    {
        const unsigned int c = q[1 + w];
        o[2 * w]      = rtc_f_to_h(iq4_nl_level(c & 15) * scale);
        o[2 * w + 1]  = rtc_f_to_h(iq4_nl_level((c >> 8) & 15) * scale);
        o[2 * w + 16] = rtc_f_to_h(iq4_nl_level((c >> 4) & 15) * scale);
        o[2 * w + 17] = rtc_f_to_h(iq4_nl_level(c >> 12) * scale);
    }
}
