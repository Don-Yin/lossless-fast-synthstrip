"""Exact mathematical equivalence tests for PolyphaseSkipConv3d and FastStripModel."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from lossless_fast_synthstrip.model import (
    ConvBlock,
    FastStripModel,
    PolyphaseSkipConv3d,
    StripModel,
)


def test_polyphase_skip_conv3d_exact_fp64():
    torch.manual_seed(0)
    up_ch, skip_ch, out_ch = 8, 6, 4
    blk = ConvBlock(up_ch + skip_ch, out_ch, activation=True, inplace=False).double().eval()
    poly = PolyphaseSkipConv3d.from_conv_block(blk, up_ch, channels_last=False).double().eval()

    x_low = torch.randn(2, up_ch, 6, 7, 8, dtype=torch.float64)
    h_skip = torch.randn(2, skip_ch, 12, 14, 16, dtype=torch.float64)

    ref = blk(torch.cat((F.interpolate(x_low, scale_factor=2, mode="nearest"), h_skip), dim=1))
    got = poly(x_low, h_skip)
    max_err = float((ref - got).abs().max().item())
    assert max_err < 1e-12, f"Expected exact FP64 identity (<1e-12), got {max_err}"


@pytest.mark.parametrize("channels_last", [False, True])
def test_polyphase_skip_conv3d_exact_fp32(channels_last: bool):
    torch.manual_seed(1)
    up_ch, skip_ch, out_ch = 32, 16, 16
    blk = ConvBlock(up_ch + skip_ch, out_ch, activation=True, inplace=False).eval()
    poly = PolyphaseSkipConv3d.from_conv_block(blk, up_ch, channels_last=channels_last).eval()

    x_low = torch.randn(1, up_ch, 8, 8, 8)
    h_skip = torch.randn(1, skip_ch, 16, 16, 16)
    if channels_last:
        x_low = x_low.contiguous(memory_format=torch.channels_last_3d)
        h_skip = h_skip.contiguous(memory_format=torch.channels_last_3d)

    ref = blk(torch.cat((F.interpolate(x_low, scale_factor=2, mode="nearest"), h_skip), dim=1))
    got = poly(x_low, h_skip)
    max_err = float((ref - got).abs().max().item())
    assert max_err < 5e-6, f"Expected exact FP32 parity (<5e-6), got {max_err}"


@pytest.mark.parametrize("slab_full_res", [False, True])
def test_fast_strip_model_matches_stock_strip_model(slab_full_res: bool):
    torch.manual_seed(2)
    stock = StripModel().eval()
    fast = FastStripModel(
        stock,
        channels_last=True,
        polyphase_skip=True,
        slab_full_res=slab_full_res,
        slab_depth=16,
    ).eval()

    # Minimum shape divisible by 2^6 = 64
    x = torch.randn(1, 1, 64, 64, 64)
    with torch.inference_mode():
        y_ref = stock(x)
        y_fast = fast(x)

    max_err = float((y_ref - y_fast).abs().max().item())
    assert y_fast.shape == y_ref.shape
    assert max_err < 5e-6, f"FastStripModel(slab={slab_full_res}) max_err={max_err}"


def test_fast_strip_model_batched_parity():
    torch.manual_seed(3)
    stock = StripModel().eval()
    fast = FastStripModel(stock, channels_last=True, polyphase_skip=True, slab_full_res=False).eval()

    x = torch.randn(2, 1, 64, 64, 64)
    with torch.inference_mode():
        y_ref = stock(x)
        y_fast = fast(x)
    assert float((y_ref - y_fast).abs().max().item()) < 5e-6
