// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <cstddef>
#include <cstdint>
#include "weights_ahead_args.cuh"

// The weights of the launches to come, brought into the last-level cache of an RDNA3 GPU by a few threads in a queue of their own
// while the launches that compute leave the memory idle (weights_ahead.cpp)

struct WeightsRange
{
    const void* data;
    size_t bytes;
};

// Switches the reads on (1) or off (0) for all devices, or leaves it to the device (-1), as EXL3_WEIGHTS_AHEAD does when it is
// set, or is not; returns what was set before
int weights_ahead_enable(int on);

// A pass starts: launches that read the same weights in the same order every time, such as a decode step of a model. pass: a
// number of its own, 0 for launches that are not part of one
void weights_ahead_begin(int device, int64_t pass);

// The pass goes on with a launch that reads these weights, in this order. Its kernel calls weights_mark
WeightsMark weights_ahead_read(int device, const WeightsRange* r, int count);

// For tests: whether launches belong to a pass that is read ahead
bool weights_ahead_active(int device);

// The weights of a pass are about to be freed
void weights_ahead_drop(int64_t pass);
