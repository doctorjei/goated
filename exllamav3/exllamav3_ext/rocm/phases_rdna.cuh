// Copyright (c) 2026 Jei Blanchard and, for what comes from Gufo as described below, the gufo contributors. MIT License

#pragma once

// For kernels that do in one launch what took several. The work of a phase is a list of items that the running blocks take
// from a counter, and what needs the results of a phase waits until its items are counted done. Only a running block ever
// holds an item, so a launch neither needs all its blocks to be resident nor can it deadlock as long as a block that waits
// for a phase has first seen all items of that phase taken. The last block to leave zeroes the counters for the next launch.
//
// Ported from Gufo (license below), src/families/qwen/qwen4exp_kernels/hc_mix_fused.hip.hpp.

// MIT License
//
// Copyright (c) 2026 gufo contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// The next item of a phase, for the whole block
__device__ __forceinline__ unsigned take(unsigned* counter, unsigned* item)
{
    __syncthreads();                // readers of the previous item
    if (threadIdx.x == 0) *item = atomicAdd(counter, 1u);
    __syncthreads();
    return *item;
}

// Publishes what the block wrote, then counts its item done; true in thread 0 of the block that finished the last one
__device__ __forceinline__ bool finish(unsigned* counter, unsigned count)
{
    __threadfence();
    __syncthreads();
    return threadIdx.x == 0 && __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == count - 1;
}

// Waits for `count` finished items; their results are read from L2 after it
__device__ __forceinline__ void wait_for(unsigned* counter, unsigned count)
{
    if (threadIdx.x == 0)
        while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < count)
            __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

__device__ __forceinline__ void clear(unsigned* counter)
{
    __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Keeps a value's arithmetic from being folded into what follows
__device__ __forceinline__ float keep(float v)
{
    asm volatile("" : "+v"(v));
    return v;
}
