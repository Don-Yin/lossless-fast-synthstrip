"""Fast lossless SynthStrip 3D U-Net with exact polyphase skip-concat folding and Triton fusion.

Architecture and checkpoint weights follow FreeSurfer 7.4.1 ``mri_synthstrip``
(Hoopes et al., NeuroImage 206, 2022, 119474).

Key exact mathematical identity (``PolyphaseSkipConv3d``):
At every decoder upsampling junction, stock SynthStrip computes:

    y = LeakyReLU(Conv3d(cat([Upsample2x_nearest(x_low), h_skip]), [W_up, W_skip], b))

Splitting the 3x3x3 kernel along input channels into ``W_up`` and ``W_skip`` gives:

    y = LeakyReLU(Polyphase2x2x2Conv3d(x_low, Fold(W_up)) + Conv3d(h_skip, W_skip, b))

This identity is exact in real arithmetic (0-error up to float summation order),
eliminates all 6 ``Upsample`` and 6 ``torch.cat`` allocations (~5.4 GB peak savings at 256^3),
reduces upsampled-branch FLOPs by 27/8 (3.375x), and fuses the 8-phase unpack + skip-add +
LeakyReLU into a single in-place Triton pass on CUDA (zero full-resolution temp buffer).
"""

from __future__ import annotations

import importlib.util
from functools import cache
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_CL = torch.channels_last_3d
_TRITON_INSTALLED = importlib.util.find_spec("triton") is not None
_SLAB_DEPTH = 16


def fold_nearest_weight_channel_fastest(w: Tensor) -> Tensor:
    """Fold ``(C_out, C_in, 3, 3, 3)`` into ``(8 * C_out, C_in, 2, 2, 2)`` in ``(pd, ph, pw, c_out)`` order."""
    for axis in (2, 4, 6):
        left, middle, right = w.unbind(axis)
        even = torch.stack((left, middle + right), dim=axis)
        odd = torch.stack((left + middle, right), dim=axis)
        w = torch.stack((even, odd), dim=axis)
    return w.permute(2, 4, 6, 0, 1, 3, 5, 7).flatten(0, 3)


@cache
def _get_triton_unpack_add_lrelu_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _unpack_add_lrelu_kernel(
        z_ptr,
        y_ptr,
        total_voxels,
        d_lo,
        h_lo,
        w_lo,
        d_hi,
        h_hi,
        w_hi,
        neg_slope,
        C_OUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < total_voxels

        # Decompose flat voxel index into (n, od, oh, ow)
        hw_hi = h_hi.to(tl.int64) * w_hi.to(tl.int64)
        dhw_hi = d_hi.to(tl.int64) * hw_hi
        n = offs_m // dhw_hi
        rem = offs_m - n * dhw_hi
        od = rem // hw_hi
        rem = rem - od * hw_hi
        oh = rem // w_hi
        ow = rem - oh * w_hi

        pd = od & 1
        ph = oh & 1
        pw = ow & 1
        id_ = (od >> 1) + pd
        ih_ = (oh >> 1) + ph
        iw_ = (ow >> 1) + pw
        phase = (pd << 2) | (ph << 1) | pw

        zd_stride = (h_lo + 1).to(tl.int64) * (w_lo + 1).to(tl.int64)
        zn_stride = (d_lo + 1).to(tl.int64) * zd_stride
        z_vox = n * zn_stride + id_ * zd_stride + ih_ * (w_lo + 1).to(tl.int64) + iw_

        c = tl.arange(0, C_OUT).to(tl.int64)
        z_offs = (z_vox[:, None] * (8 * C_OUT) + phase[:, None] * C_OUT + c[None, :])
        y_offs = (offs_m[:, None] * C_OUT + c[None, :])

        z_val = tl.load(z_ptr + z_offs, mask=mask_m[:, None], other=0.0)
        y_val = tl.load(y_ptr + y_offs, mask=mask_m[:, None], other=0.0)
        s = z_val + y_val
        out = tl.where(s >= 0.0, s, s * neg_slope)
        tl.store(y_ptr + y_offs, out, mask=mask_m[:, None])

    return _unpack_add_lrelu_kernel


def _unpack_add_lrelu_inplace_(
    z: Tensor,
    y: Tensor,
    negative_slope: float = 0.2,
) -> Tensor:
    """Add 8-phase polyphase output ``z`` into ``y`` and apply LeakyReLU in place (zero full-res temp)."""
    n, c_out, d2, h2, w2 = y.shape
    d, h, w = d2 // 2, h2 // 2, w2 // 2

    if (
        y.is_cuda
        and _TRITON_INSTALLED
        and (c_out & (c_out - 1)) == 0
        and 1 <= c_out <= 128
        and y.is_contiguous(memory_format=_CL)
        and z.is_contiguous(memory_format=_CL)
    ):
        kernel = _get_triton_unpack_add_lrelu_kernel()
        z_ndhwc = z.permute(0, 2, 3, 4, 1)
        y_ndhwc = y.permute(0, 2, 3, 4, 1)
        total_voxels = n * d2 * h2 * w2
        block_m = 64 if c_out <= 32 else 32
        grid = ((total_voxels + block_m - 1) // block_m,)
        kernel[grid](
            z_ndhwc,
            y_ndhwc,
            total_voxels,
            d,
            h,
            w,
            d2,
            h2,
            w2,
            float(negative_slope),
            C_OUT=c_out,
            BLOCK_M=block_m,
            num_warps=4,
        )
        return y

    # Exact PyTorch fallback (CPU / MPS / arbitrary channel count): still zero full-res up buffer.
    use_cl = y.is_contiguous(memory_format=_CL) and z.is_contiguous(memory_format=_CL)
    z_view = z.permute(0, 2, 3, 4, 1) if use_cl else z
    y_view = y.permute(0, 2, 3, 4, 1) if use_cl else y
    for pd in (0, 1):
        for ph in (0, 1):
            for pw in (0, 1):
                p = (pd << 2) | (ph << 1) | pw
                c_sl = slice(p * c_out, (p + 1) * c_out)
                if use_cl:
                    y_view[:, pd::2, ph::2, pw::2, :].add_(
                        z_view[:, pd : d + pd, ph : h + ph, pw : w + pw, c_sl]
                    )
                else:
                    y_view[:, :, pd::2, ph::2, pw::2].add_(
                        z_view[:, c_sl, pd : d + pd, ph : h + ph, pw : w + pw]
                    )
    F.leaky_relu_(y, negative_slope=negative_slope)
    return y


class ConvBlock(nn.Module):
    """Stock FreeSurfer 7.4.1 Conv3d(3x3x3, pad=1) + optional LeakyReLU(0.2)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        activation: bool = True,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, 1, 1)
        self.activation = nn.LeakyReLU(0.2, inplace=inplace) if activation else None

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv(x)
        return self.activation(out) if self.activation is not None else out


class StripModel(nn.Module):
    """Stock FreeSurfer 7.4.1 7-level SynthStrip v1 U-Net (exact checkpoint state_dict keys)."""

    def __init__(self, *, inplace: bool = False) -> None:
        super().__init__()
        features = (16, 32, 64, 64, 64, 64, 64)
        self.nb_levels = len(features)
        self.pooling = [nn.MaxPool3d(2) for _ in features]
        self.upsampling = [nn.Upsample(scale_factor=2, mode="nearest") for _ in features]
        self.encoder = nn.ModuleList()
        previous = 1
        saved = [1]
        for channels in features[:-1]:
            self.encoder.append(
                nn.ModuleList(
                    [
                        ConvBlock(previous, channels, inplace=inplace),
                        ConvBlock(channels, channels, inplace=inplace),
                    ]
                )
            )
            previous = channels
            saved.append(channels)
        self.decoder = nn.ModuleList()
        for level, channels in enumerate(reversed(features[1:])):
            self.decoder.append(
                nn.ModuleList(
                    [
                        ConvBlock(previous, channels, inplace=inplace),
                        ConvBlock(channels, channels, inplace=inplace),
                    ]
                )
            )
            previous = channels + saved[-1 - level]
        self.remaining = nn.ModuleList(
            [
                ConvBlock(previous, 16, inplace=inplace),
                ConvBlock(16, 16, inplace=inplace),
                ConvBlock(16, 1, activation=False),
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        history = [x]
        for level, convs in enumerate(self.encoder):
            for conv in cast(nn.ModuleList, convs):
                x = conv(x)
            history.append(x)
            x = self.pooling[level](x)
        for level, convs in enumerate(self.decoder):
            for conv in cast(nn.ModuleList, convs):
                x = conv(x)
            x = torch.cat((self.upsampling[level](x), history.pop()), dim=1)
        for conv in self.remaining:
            x = conv(x)
        return x


class PolyphaseSkipConv3d(nn.Module):
    """Exact algebraic replacement for ``LeakyReLU(Conv3d(cat([Upsample2x(x_low), h_skip])))``.

    Computes ``Polyphase2x2x2(x_low, Fold(W_up))`` on the pre-upsample 1/8th grid and
    ``Conv3d(h_skip, W_skip, bias)`` on the skip tensor, then fuses unpack + add + LeakyReLU
    in-place with zero upsample or concatenation buffers.
    """

    w_up_folded: Tensor
    w_skip: Tensor
    bias: Tensor | None

    def __init__(
        self,
        up_channels: int,
        skip_channels: int,
        out_channels: int,
        *,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.up_channels = int(up_channels)
        self.skip_channels = int(skip_channels)
        self.out_channels = int(out_channels)
        self.negative_slope = float(negative_slope)
        self.register_buffer("w_up_folded", torch.empty(0), persistent=False)
        self.register_buffer("w_skip", torch.empty(0), persistent=False)
        self.register_buffer("bias", None, persistent=False)

    @classmethod
    @torch.no_grad()
    def from_conv_block(
        cls,
        block: ConvBlock,
        up_channels: int,
        *,
        channels_last: bool = True,
    ) -> "PolyphaseSkipConv3d":
        w = block.conv.weight.detach()
        b = None if block.conv.bias is None else block.conv.bias.detach().clone()
        c_out, c_in = int(w.shape[0]), int(w.shape[1])
        skip_channels = c_in - int(up_channels)
        if skip_channels <= 0:
            raise ValueError(f"Expected up_channels < {c_in}, got {up_channels}")
        slope = float(block.activation.negative_slope) if block.activation is not None else 0.0
        mod = cls(up_channels, skip_channels, c_out, negative_slope=slope)
        w_up = w[:, :up_channels].contiguous()
        w_sk = w[:, up_channels:].contiguous()
        wf = fold_nearest_weight_channel_fastest(w_up)
        if channels_last:
            wf = wf.contiguous(memory_format=_CL)
            w_sk = w_sk.contiguous(memory_format=_CL)
        else:
            wf = wf.contiguous()
            w_sk = w_sk.contiguous()
        mod.w_up_folded = wf
        mod.w_skip = w_sk
        mod.bias = b
        return mod

    def forward(self, x_low: Tensor, h_skip: Tensor) -> Tensor:
        z = F.conv3d(x_low, self.w_up_folded, None, padding=1)
        y = F.conv3d(h_skip, self.w_skip, self.bias, padding=1)
        return _unpack_add_lrelu_inplace_(z, y, negative_slope=self.negative_slope)


def _clone_conv_block(block: ConvBlock, *, inplace: bool = True) -> ConvBlock:
    has_act = block.activation is not None
    cloned = ConvBlock(
        block.conv.in_channels,
        block.conv.out_channels,
        activation=has_act,
        inplace=inplace and has_act,
    )
    with torch.no_grad():
        cloned.conv.weight.copy_(block.conv.weight)
        if block.conv.bias is not None and cloned.conv.bias is not None:
            cloned.conv.bias.copy_(block.conv.bias)
    return cloned


def _conv_block_slabbed(x: Tensor, block: ConvBlock, slab_depth: int = _SLAB_DEPTH) -> Tensor:
    depth = x.shape[2]
    out: Tensor | None = None
    for start in range(0, depth, slab_depth):
        stop = min(start + slab_depth, depth)
        lo, hi = max(0, start - 1), min(depth, stop + 1)
        tile = block(x[:, :, lo:hi])
        if out is None:
            out = tile.new_empty((tile.shape[0], tile.shape[1], depth, tile.shape[3], tile.shape[4]))
        out[:, :, start:stop] = tile[:, :, start - lo : stop - lo]
        del tile
    assert out is not None
    return out


class FastStripModel(nn.Module):
    """Lossless accelerated FreeSurfer SynthStrip v1 inference model.

    Loads directly from stock ``synthstrip.1.pt`` / ``synthstrip.nocsf.1.pt`` checkpoints
    with zero weight conversion on disk. Applies:
    1. Exact ``PolyphaseSkipConv3d`` at all 6 upsample+skip+conv junctions (3.375x fewer
       upsampled-branch FLOPs, zero ``Upsample`` and zero ``torch.cat`` buffers).
    2. Fused Triton in-place unpack+add+LeakyReLU on CUDA (zero full-res temp tensor).
    3. ``channels_last_3d`` (NDHWC) layout + in-place ``LeakyReLU(0.2)``.
    4. Immediate skip release + dead ``x_history[0]`` elimination.
    5. Optional exact depth-slabbed full-res mode for memory-bounded CPU hosts.
    """

    def __init__(
        self,
        stock_model: StripModel,
        *,
        channels_last: bool = True,
        polyphase_skip: bool = True,
        slab_full_res: bool = False,
        slab_depth: int = _SLAB_DEPTH,
    ) -> None:
        super().__init__()
        self.channels_last = bool(channels_last)
        self.polyphase_skip = bool(polyphase_skip)
        self.slab_full_res = bool(slab_full_res)
        self.slab_depth = int(slab_depth)

        # Encoder: keep exact ConvBlocks with inplace=True LeakyReLU
        self.enc_blocks = nn.ModuleList(
            nn.ModuleList(_clone_conv_block(cast(ConvBlock, blk)) for blk in cast(nn.ModuleList, pair))
            for pair in stock_model.encoder
        )

        # Bottleneck (decoder[0], no incoming skip)
        self.bottleneck = nn.ModuleList(
            _clone_conv_block(cast(ConvBlock, blk)) for blk in cast(nn.ModuleList, stock_model.decoder[0])
        )

        # Decoder levels 1..5 + final full-res level (remaining[0])
        up_ch_seq = (64, 64, 64, 64, 64, 32)
        self.dec_entry = nn.ModuleList()
        self.dec_second = nn.ModuleList()

        for level_idx in range(1, len(stock_model.decoder)):
            convs = cast(nn.ModuleList, stock_model.decoder[level_idx])
            c0, c1 = cast(ConvBlock, convs[0]), cast(ConvBlock, convs[1])
            up_ch = up_ch_seq[level_idx - 1]
            self.dec_entry.append(
                PolyphaseSkipConv3d.from_conv_block(c0, up_ch, channels_last=self.channels_last)
                if self.polyphase_skip
                else _clone_conv_block(c0)
            )
            self.dec_second.append(_clone_conv_block(c1))

        rem0 = cast(ConvBlock, stock_model.remaining[0])
        rem1 = cast(ConvBlock, stock_model.remaining[1])
        rem2 = cast(ConvBlock, stock_model.remaining[2])
        self.rem0: nn.Module = (
            PolyphaseSkipConv3d.from_conv_block(rem0, up_ch_seq[5], channels_last=self.channels_last)
            if self.polyphase_skip
            else _clone_conv_block(rem0)
        )
        self.rem1 = _clone_conv_block(rem1)
        self.rem2 = _clone_conv_block(rem2, inplace=False)

        self.pool = nn.MaxPool3d(2)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        if self.channels_last:
            self._apply_channels_last()

    def _apply_channels_last(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Conv3d):
                mod.weight.data = mod.weight.data.contiguous(memory_format=_CL)
            elif isinstance(mod, PolyphaseSkipConv3d):
                mod.w_up_folded = mod.w_up_folded.contiguous(memory_format=_CL)
                mod.w_skip = mod.w_skip.contiguous(memory_format=_CL)

    def to(self, *args: Any, **kwargs: Any) -> "FastStripModel":
        super().to(*args, **kwargs)
        if self.channels_last:
            self._apply_channels_last()
        return self

    @classmethod
    def from_checkpoint(
        cls,
        weights_path: str | Any,
        *,
        device: torch.device | str = "cpu",
        channels_last: bool = True,
        polyphase_skip: bool = True,
        slab_full_res: bool = False,
        slab_depth: int = _SLAB_DEPTH,
    ) -> "FastStripModel":
        """Load directly from a FreeSurfer ``synthstrip[.nocsf].1.pt`` checkpoint."""
        dev = torch.device(device)
        stock = StripModel()
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        stock.load_state_dict(state, strict=True)
        fast = cls(
            stock,
            channels_last=channels_last,
            polyphase_skip=polyphase_skip,
            slab_full_res=slab_full_res,
            slab_depth=slab_depth,
        )
        return fast.to(dev).eval()

    def forward(self, x: Tensor) -> Tensor:
        if self.channels_last and x.ndim == 5 and not x.is_contiguous(memory_format=_CL):
            x = x.contiguous(memory_format=_CL)

        skips: list[Tensor] = []
        for level, pair in enumerate(self.enc_blocks):
            convs = cast(nn.ModuleList, pair)
            if level == 0 and self.slab_full_res:
                x = _conv_block_slabbed(x, cast(ConvBlock, convs[0]), self.slab_depth)
                x = _conv_block_slabbed(x, cast(ConvBlock, convs[1]), self.slab_depth)
            else:
                x = convs[0](x)
                x = convs[1](x)
            skips.append(x)
            x = self.pool(x)

        for blk in self.bottleneck:
            x = blk(x)

        for entry, second in zip(self.dec_entry, self.dec_second, strict=True):
            skip = skips.pop()
            if self.polyphase_skip:
                x = cast(PolyphaseSkipConv3d, entry)(x, skip)
            else:
                x = entry(torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), skip), dim=1))
            del skip
            x = second(x)

        skip0 = skips.pop()
        if self.polyphase_skip:
            if self.slab_full_res:
                # Memory-bounded full-res skip-conv using polyphase on 1/8th grid + slabbed skip conv!
                p_mod = cast(PolyphaseSkipConv3d, self.rem0)
                z = F.conv3d(x, p_mod.w_up_folded, None, padding=1)
                del x
                d_hi = skip0.shape[2]
                out: Tensor | None = None
                for start in range(0, d_hi, self.slab_depth):
                    stop = min(start + self.slab_depth, d_hi)
                    lo, hi = max(0, start - 1), min(d_hi, stop + 1)
                    tile = F.conv3d(skip0[:, :, lo:hi], p_mod.w_skip, p_mod.bias, padding=1)
                    tile = tile[:, :, start - lo : stop - lo]
                    if out is None:
                        out = tile.new_empty(
                            (tile.shape[0], tile.shape[1], d_hi, tile.shape[3], tile.shape[4])
                        )
                        if self.channels_last:
                            out = out.contiguous(memory_format=_CL)
                    out[:, :, start:stop] = tile
                    del tile
                del skip0
                assert out is not None
                x = _unpack_add_lrelu_inplace_(z, out, negative_slope=p_mod.negative_slope)
                del z
            else:
                x = cast(PolyphaseSkipConv3d, self.rem0)(x, skip0)
                del skip0
        else:
            x = self.rem0(torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), skip0), dim=1))
            del skip0

        if self.slab_full_res:
            x = _conv_block_slabbed(x, self.rem1, self.slab_depth)
            x = _conv_block_slabbed(x, self.rem2, self.slab_depth)
        else:
            x = self.rem1(x)
            x = self.rem2(x)
        return x


__all__ = [
    "ConvBlock",
    "FastStripModel",
    "PolyphaseSkipConv3d",
    "StripModel",
    "fold_nearest_weight_channel_fastest",
]
