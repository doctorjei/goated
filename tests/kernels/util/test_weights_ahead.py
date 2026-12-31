# Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

import os
import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext

pytestmark = pytest.mark.rocm_only


def test_setting_round_trip():
    # -1 leaves the reads to the device, which is what holds without EXL3_WEIGHTS_AHEAD
    before = ext.weights_ahead_enable(1)
    try:
        if not os.environ.get("EXL3_WEIGHTS_AHEAD"):
            assert before == -1
        assert ext.weights_ahead_enable(0) == 1
        assert ext.weights_ahead_enable(-5) == 0
        assert ext.weights_ahead_enable(True) == -1
        assert ext.weights_ahead_enable(False) == 1
    finally:
        ext.weights_ahead_enable(before)


def test_default_follows_the_device(device):
    strix = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx1151"
    before = ext.weights_ahead_enable(-1)
    try:
        for i in range(3):
            ext.weights_ahead_begin(device.index, 12345)
        assert ext.weights_ahead_active(device.index) == strix
        ext.weights_ahead_enable(0)
        ext.weights_ahead_begin(device.index, 12345)
        assert not ext.weights_ahead_active(device.index)
        ext.weights_ahead_enable(1)
        ext.weights_ahead_begin(device.index, 12345)
        assert ext.weights_ahead_active(device.index)
        ext.weights_ahead_begin(device.index, 0)
        assert not ext.weights_ahead_active(device.index)
    finally:
        ext.weights_ahead_enable(before)
        ext.weights_ahead_begin(device.index, 0)
        ext.weights_ahead_drop(12345)
