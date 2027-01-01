// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// Launches the expert kernels, rtc_kernels/goat_experts.cuh

#include "moe_experts.hpp"

#include <string>
#include <utility>
#include <vector>
#include "../cuda_drv.h"
#include "../rtc_kernel.h"

namespace goat
{
namespace
{

enum { GATE_UP, DOWN, GROUP_COUNT, GROUP_SCAN, GROUP_SCATTER, ROTATE_INPUT, GATE_UP_PROMPT, DOWN_PROMPT, COMBINE };  // KERNEL_KIND

/// Blocks of 128 weights in a row of `width`, a hidden size or an expert width: 2,048 and 512 (Qwen4) or 2,560 and 640 (Flash-Next).
/// Zero for others.
int blocks_of(bool hidden, unsigned type, unsigned width)
{
    const int nb = (int) width / 128;
    return GoatGroup(type) && width % 128 == 0 && (nb == (hidden ? 16 : 4) || nb == (hidden ? 20 : 5)) ? nb : 0;
}

/// Tokens a prompt-pass item takes; 0 for the decode kernels.
int prompt_tile(const I4rExpertArgs& a) { return !I4rPromptBatch(a.n_tokens) ? 0 : a.n_tokens >= kWideTileTokens ? 128 : 64; }

void launch(int device, int kind, int grid, int threads, void** args, cudaStream_t stream, size_t shared = 0, unsigned type = 0, int blocks = 0, int tokens = 0)
{
    static const char* names[] = { "goat_gate_up_rtc", "goat_down_rtc", "goat_group_count_rtc", "goat_group_scan_rtc", "goat_group_scatter_rtc", "goat_rotate_input_rtc", "goat_gate_up_prompt_rtc", "goat_down_prompt_rtc", "goat_combine_rtc" };
#if defined(USE_ROCM)
    static const std::vector<std::string> options;
#else
    static const std::vector<std::string> options = { "-default-device", "--device-int128" };
#endif
    const std::string t = std::to_string(type), b = std::to_string(blocks), n = std::to_string(tokens);
    auto kernel = rtc_get_or_compile(
        device, std::string(names[kind]) + "_" + t + "_" + b + "_" + n, {"rtc_kernels/goat_experts.cuh"}, names[kind],
        {{"KERNEL_KIND", std::to_string(kind)}, {"K_TYPE", t}, {"K_BLOCKS", b}, {"K_TOKENS", n}}, options, threads, 1, 1);
    if (shared > 48 * 1024) kernel->set_max_dynamic_smem(shared);
    kernel->launch(grid, 1, 1, args, stream, (int) shared);
}

}  // namespace

bool ExpertsSupported(unsigned type, unsigned hidden, unsigned ff, unsigned used)
{
    const int nb = blocks_of(true, type, hidden);
    return nb && (int) used <= MaxDecodeUsed(nb) && blocks_of(false, type, ff);
}

void I4rGateUp(const I4rExpertArgs& a, int device, cudaStream_t stream)
{
    void* args[] = { const_cast<I4rExpertArgs*>(&a) };
    const int nb = blocks_of(true, a.gate_type, a.hidden);
    TORCH_CHECK(nb, "goat experts: no kernel for this format of gate and up");
    int tile = prompt_tile(a);
    if (!tile) return launch(device, GATE_UP, a.n_tokens * a.used * (a.ff / 128), kGateUpThreads, args, stream, GateUpSharedBytes(nb, a.n_tokens), a.gate_type, nb);

    int slots = a.n_tokens * a.used, blocks = a.n_tokens * a.hidden / 128, experts = a.n_experts;
    I4rExpertArgs g = a;
    exl3_gpu_memset_async(a.group_offsets, 0, (a.n_experts + 1) * 4, stream);
    void* count[] = { &g.ids, &slots, &g.group_offsets };
    launch(device, GROUP_COUNT, (slots + 255) / 256, 256, count, stream);
    void* scan[] = { &g.group_offsets, &g.group_cursor, &experts, &tile, &g.group_items, &g.group_n_items };
    launch(device, GROUP_SCAN, 1, 32, scan, stream);
    void* scatter[] = { &g.ids, &slots, &g.group_cursor, &g.group_slots };
    launch(device, GROUP_SCATTER, (slots + 255) / 256, 256, scatter, stream);
    void* rotate[] = { &g, &blocks };
    launch(device, ROTATE_INPUT, (blocks + 7) / 8, 256, rotate, stream);
    launch(device, GATE_UP_PROMPT, (a.ff / 128) * I4rPromptItems(slots, a.n_experts), kThreads, args, stream, 0, a.gate_type, nb, tile);
}

void I4rDown(const I4rExpertArgs& a, int device, cudaStream_t stream)
{
    void* args[] = { const_cast<I4rExpertArgs*>(&a), nullptr };
    const int nb = blocks_of(false, a.down_type, a.ff), tile = prompt_tile(a);
    TORCH_CHECK(nb, "goat experts: no kernel for this format of down");
    if (!tile) return launch(device, DOWN, a.hidden / 128, kDownThreads, args, stream, DownSharedBytes(nb, a.n_tokens * a.used), a.down_type, nb);

    launch(device, DOWN_PROMPT, (a.hidden / kTileRows) * I4rPromptItems(a.n_tokens * a.used, a.n_experts), kThreads, args, stream, 0, a.down_type, nb, tile);
    int total = a.n_tokens * (a.hidden / 128);
    args[1] = &total;
    launch(device, COMBINE, (total + 7) / 8, 256, args, stream);
}

}  // namespace goat
