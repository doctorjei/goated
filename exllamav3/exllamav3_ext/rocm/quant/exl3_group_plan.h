// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// How a launch of EXL3 matrices is laid out

#include <algorithm>
#include "exl3_group_rdna.cuh"
#include "../../util.h"

namespace exl3_group
{

// The blocks of a matrix: its input is split only to reach about 80, which all run at once on Strix Halo, and not below four
// segments, as each split costs a staging and a partial sum. Slices of 16 segments fit LDS at every number of rows
constexpr int TARGET_BLOCKS = 80;
constexpr int MIN_SEGMENTS = 4;
constexpr int MAX_LDS = 64 * 1024;
constexpr int MAX_ROWS = EXL3_GROUP_MAX_ROWS;

// LDS of a block: the rotated inputs, fp16, segment by segment and row by row, then a step's codes for each warp; when both are
// used, over them the sums of each pair of warps, and the rows of a convolution
inline size_t shared_bytes(int K, int rows, int per, int waves, bool conv)
{
    return MAX((size_t) rows * per * SEG * 2 + (size_t) waves * staged_bytes(K), ((size_t) waves / 2 * rows + (conv ? CONV - 1 + rows : 0)) * SEG * 4);
}

struct Split { int splits, per, waves; };

inline Split split_for(int size_n, int cols)
{
    const int segments = cols / SEG;
    Split s;
    s.splits = MAX(MAX(1, CEIL_DIVIDE(segments, MAX_SEGMENTS)), MIN(TARGET_BLOCKS / (size_n / SEG), segments / MIN_SEGMENTS));
    s.per = CEIL_DIVIDE(segments, s.splits);
    s.splits = CEIL_DIVIDE(segments, s.per);
    s.waves = 8;
    while (s.waves < s.per) s.waves *= 2;
    return s;
}

struct Shape { int blocks, waves, per; size_t partials, counters; };

inline Shape shape_of(const Exl3GroupMatrix* m, int count, int cols)
{
    Shape s = {};
    for (int i = 0; i < count; ++i)
    {
        const Split p = split_for(m[i].size_n, cols);
        const int bands = m[i].size_n / SEG;
        s.blocks += bands * p.splits;
        s.waves = MAX(s.waves, p.waves);
        s.per = MAX(s.per, p.per);
        if (p.splits > 1)
        {
            s.partials += (size_t) bands * p.splits * MAX_ROWS * SEG;
            s.counters += (size_t) bands * MAX_ROWS;
        }
    }
    return s;
}

inline WeightsRange weights_of(const Exl3GroupMatrix& m, int cols, int K) { return {m.trellis, (size_t) cols * m.size_n / 8 * K}; }

// The blocks for the matrices of a launch
inline Plan make_plan(const void* x, const float* gate, int cols, const Exl3GroupMatrix* m, int count, int K, const Exl3GroupConv* conv, const Scratch& w)
{
    Plan g = {};
    g.x = x;
    g.gate = gate;
    g.count = count;
    g.cols = cols;
    if (conv) g.conv = *conv;
    int begin = 0;
    size_t partials = 0, counters = 0;
    for (int i = 0; i < count; ++i)
    {
        const Split p = split_for(m[i].size_n, cols);
        const int bands = m[i].size_n / SEG;
        Part& t = g.part[i];
        t.codes = (const uint8_t*) m[i].trellis;
        t.su = (const rtc_half*) m[i].suh;
        t.sv = (const rtc_half*) m[i].svh;
        t.out = m[i].out;
        t.out2 = m[i].out2;
        t.partials = w.partials + partials;
        t.counters = w.counters + counters;
        t.stride = (uint32_t) (m[i].size_n / 16) * 32 * K;
        t.begin = begin;
        t.splits = p.splits;
        t.per = p.per;
        t.out_stride = m[i].out_stride;
        t.out_float = m[i].out_float;
        t.chunk = m[i].chunk;
        t.conv = conv ? m[i].conv : -1;
        begin += bands * p.splits;
        if (p.splits > 1)
        {
            partials += (size_t) bands * p.splits * MAX_ROWS * SEG;
            counters += (size_t) bands * MAX_ROWS;
        }
    }
    return g;
}

}  // namespace exl3_group
