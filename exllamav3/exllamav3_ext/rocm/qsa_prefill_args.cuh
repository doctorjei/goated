// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Dimensions and arguments of the kernels of rtc_kernels/qsa_select_rdna.cuh and qsa_attend_rdna.cuh, for them and their launchers (qsa_prefill.cpp)

struct rtc_half;

namespace qsa
{

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int RATIO = 4;                        // tokens of a selection block
constexpr int PAGE_BLOCKS = 256 / RATIO;        // selection blocks of a cache page
constexpr int TOP = 512;                        // blocks that a token attends to, not counting its own incomplete one
constexpr int INDEX_HEADS = 4;
constexpr int INDEX_DIM = 128;
constexpr int KV_HEADS = 2;
constexpr int DIM = 256;                        // of a head
constexpr int GQA = 8;                          // heads to a key head
constexpr int HEADS = KV_HEADS * GQA;
constexpr int GROUP = 4;                        // tokens that share a list in a prompt pass

template <int QUERIES> constexpr int LIST = QUERIES * TOP + 4;      // blocks of a list; the last tokens' own come on top

constexpr int WARP_TOKENS = 4;
constexpr int BLOCK_TOKENS = WARPS * WARP_TOKENS;
constexpr int NOTES = 1024;                     // blocks a token has room for
constexpr int SPLITS = 16;                      // blocks that share the keys of a token in a decode step
constexpr int PART = 2 * THREADS + 4;           // float4s that one of them leaves: two for each lane, four for the rows

struct Selection
{
    const rtc_half* q;              // (tokens, INDEX_HEADS, INDEX_DIM)
    const rtc_half* keys;           // (pages, PAGE_BLOCKS, INDEX_DIM)
    const int* table;               // pages of the sequence
    int* scores;                    // (tokens, NOTES) bits of floats: scratch
    int* blocks;                    // (tokens, NOTES): scratch
    uint32_t* lists;                // (groups, LIST): place of a block in the cache, in the top bits the tokens that want it
    int* counts;                    // (groups)
    int pages;
    int pos0;
    int tokens;
};

struct Attention
{
    const rtc_half* q;              // (tokens, heads, DIM)
    const rtc_half* k;              // (tokens of the cache, KV_HEADS, DIM)
    const rtc_half* v;
    // Of a prompt
    const uint32_t* lists;          // (groups, LIST)
    const int* counts;              // (groups)
    // Of a decode step
    const int* chosen;              // (tokens, TOP): complete blocks in ascending order, then negative numbers
    const int* table;               // cache pages of the sequence
    float* partials;                // (tokens, KV_HEADS, SPLITS, PART) float4: scratch
    unsigned* arrivals;             // (tokens, KV_HEADS): zeros between launches
    const rtc_half* gate;           // (tokens, heads, DIM) or null: before the sigmoid
    rtc_half* out;                  // (tokens, heads, DIM)
    int pos0;
    int tokens;
    float scale;
};

}  // namespace qsa
