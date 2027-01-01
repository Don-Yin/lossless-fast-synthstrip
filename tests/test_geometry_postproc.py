"""Unit tests for exact FreeSurfer geometry, unconform tiers, and cc3d postprocessing."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.ndimage as ndi
import torch

from lossless_fast_synthstrip.geometry import (
    conform_volume,
    detect_signed_perm_shift,
    fast_bbox_gt_zero,
    fast_largest_cc_fill,
    fast_percentile_99,
    reorient_to_lia,
    reshape_centered,
    resize_1mm_nearest,
    unconform_sdt_numpy,
    unconform_sdt_torch,
)


def test_fast_bbox_gt_zero_matches_nonzero():
    rng = np.random.default_rng(7)
    arr = np.zeros((20, 24, 18), dtype=np.float32)
    arr[3:15, 5:19, 2:14] = rng.uniform(-1.0, 2.0, size=(12, 14, 12)).astype(np.float32)
    got = fast_bbox_gt_zero(arr)
    nz = np.nonzero(arr > 0)
    ref = tuple(slice(int(c.min()), int(c.max()) + 1) for c in nz)
    assert got == ref

    # All non-positive edge case
    empty = -np.abs(arr)
    assert fast_bbox_gt_zero(empty) == (slice(0, 20), slice(0, 24), slice(0, 18))


def test_fast_percentile_99_exact_match():
    rng = np.random.default_rng(11)
    for frac_zero in (0.0, 0.3, 0.85, 0.995, 1.0):
        arr = rng.exponential(scale=50.0, size=(32, 32, 32)).astype(np.float32)
        arr[rng.random(arr.shape) < frac_zero] = 0.0
        ref = float(np.percentile(arr, 99, method="linear"))
        got = fast_percentile_99(arr)
        assert abs(ref - got) <= 1e-6 * max(1.0, abs(ref)), f"frac={frac_zero}: ref={ref}, got={got}"


def test_reorient_to_lia_and_roundtrip_unconform():
    # RAS 1 mm volume -> conform -> unconform must hit signed-permutation fast path with 0-bit error
    rng = np.random.default_rng(13)
    shape = (96, 112, 88)
    data = np.zeros(shape, dtype=np.float32)
    data[15:80, 20:95, 12:76] = rng.uniform(10.0, 100.0, size=(65, 75, 64)).astype(np.float32)
    ras_aff = np.diag([1.0, 1.0, 1.0, 1.0])
    ras_aff[:3, 3] = [-48.0, -56.0, -44.0]

    conformed = conform_volume(data, ras_aff)
    assert conformed.data.shape == (192, 192, 192)
    assert float(conformed.data.min()) >= 0.0
    assert float(conformed.data.max()) <= 1.0

    # Roundtrip synthetic SDT defined in conformed space back into RAS space
    vox2vox = np.linalg.inv(conformed.affine) @ ras_aff
    plan = detect_signed_perm_shift(vox2vox, conformed.data.shape, shape)
    assert plan is not None, "1 mm RAS<->LIA must trigger exact signed-permutation fast path"

    sdt_conf = rng.standard_normal(conformed.data.shape).astype(np.float32)
    u_np = unconform_sdt_numpy(sdt_conf, conformed.affine, shape, ras_aff, fill=100.0)
    u_torch = unconform_sdt_torch(
        torch.from_numpy(sdt_conf), conformed.affine, shape, ras_aff, fill=100.0
    ).numpy()
    u_mask = unconform_sdt_torch(
        torch.from_numpy(sdt_conf), conformed.affine, shape, ras_aff, fill=100.0, threshold=0.25
    ).numpy()
    ref_scipy = ndi.affine_transform(
        sdt_conf, vox2vox[:3, :3], offset=vox2vox[:3, 3], output_shape=shape, order=1, mode="constant", cval=100.0
    )
    assert np.array_equal(u_np, u_torch)
    assert np.allclose(u_np, ref_scipy, atol=1e-5)
    assert np.array_equal(u_mask.astype(bool), u_np < 0.25)


def test_oblique_anisotropic_unconform_torch_matches_scipy():
    rng = np.random.default_rng(19)
    # Create an oblique + anisotropic target geometry (0.8 x 0.9 x 1.2 mm rotated by 17 deg)
    theta = np.deg2rad(17.0)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    src_aff = np.eye(4, dtype=np.float64)
    src_aff[:3, :3] = rot @ np.diag([0.8, 0.9, 1.2])
    src_aff[:3, 3] = [-30.0, -35.0, -25.0]

    data = np.zeros((48, 52, 40), dtype=np.float32)
    data[6:42, 8:44, 5:35] = rng.uniform(5.0, 200.0, size=(36, 36, 30)).astype(np.float32)
    conformed = conform_volume(data, src_aff)

    # Smooth linear field so trilinear interpolation is well-conditioned
    gx, gy, gz = np.meshgrid(
        np.linspace(-20.0, 20.0, conformed.data.shape[0], dtype=np.float32),
        np.linspace(-20.0, 20.0, conformed.data.shape[1], dtype=np.float32),
        np.linspace(-20.0, 20.0, conformed.data.shape[2], dtype=np.float32),
        indexing="ij",
    )
    sdt_conf = (0.3 * gx - 0.5 * gy + 0.2 * gz).astype(np.float32)
    u_cpu = unconform_sdt_numpy(sdt_conf, conformed.affine, data.shape, src_aff, fill=100.0)
    u_t = unconform_sdt_torch(
        torch.from_numpy(sdt_conf), conformed.affine, data.shape, src_aff, fill=100.0
    ).numpy()
    u_t_mask = unconform_sdt_torch(
        torch.from_numpy(sdt_conf), conformed.affine, data.shape, src_aff, fill=100.0, threshold=1.0
    ).numpy()

    assert float(np.max(np.abs(u_cpu - u_t))) < 1e-4
    # Boundary voxels near exactly 1.0 could differ only by FP32 rounding; smooth field should match >99.99%
    agreement = float(np.mean(u_t_mask.astype(bool) == (u_cpu < 1.0)))
    assert agreement > 0.9999


def test_resize_1mm_nearest_and_reshape_centered():
    # Anisotropic 2 mm volume resized to 1 mm should double shape cleanly
    arr = np.arange(8 * 10 * 6, dtype=np.float32).reshape(8, 10, 6) + 1.0
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    resized, r_aff = resize_1mm_nearest(arr, aff, target_voxsize=1.0)
    assert resized.shape == (16, 20, 12)
    assert np.allclose(np.linalg.norm(r_aff[:3, :3], axis=0), 1.0)

    # Reshape both padding and cropping on different axes simultaneously
    reshaped, rs_aff = reshape_centered(resized, r_aff, (20, 14, 12))
    assert reshaped.shape == (20, 14, 12)
    # Center-aligned crop/pad should keep world center exact
    c_before = r_aff[:3, :3] @ (np.array(resized.shape) / 2.0) + r_aff[:3, 3]
    c_after = rs_aff[:3, :3] @ (np.array(reshaped.shape) / 2.0) + rs_aff[:3, 3]
    assert np.allclose(c_before, c_after, atol=1e-6)


def test_fast_largest_cc_fill_matches_scipy_0bit():
    rng = np.random.default_rng(29)
    for case in range(20):
        shape = (28, 30, 26)
        if case == 0:
            m = np.zeros(shape, dtype=bool)
        elif case == 1:
            m = np.ones(shape, dtype=bool)
        else:
            zz, yy, xx = np.ogrid[:28, :30, :26]
            cx, cy, cz = rng.integers(0, 28), rng.integers(0, 30), rng.integers(0, 26)
            r = rng.uniform(5.0, 12.0)
            d2 = (zz - cx) ** 2 + (yy - cy) ** 2 + (xx - cz) ** 2
            m = ((d2 <= r**2) & (d2 >= (r - 2.5) ** 2)) | (rng.random(shape) < 0.04)

        lbl, n = ndi.label(m)
        if n == 0:
            ref = np.zeros(shape, dtype=bool)
        else:
            bc = np.bincount(lbl.ravel())[1:]
            ref = ndi.binary_fill_holes(lbl == (int(np.argmax(bc)) + 1))

        got = fast_largest_cc_fill(m)
        assert np.array_equal(ref, got), f"Mismatch on case {case}"


def test_reorient_noop_on_lia():
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    lia_aff = np.array(
        [
            [-1.0, 0.0, 0.0, 10.0],
            [0.0, 0.0, 1.0, -5.0],
            [0.0, -1.0, 0.0, 8.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    out, out_aff = reorient_to_lia(data, lia_aff)
    assert np.array_equal(out, data)
    assert np.allclose(out_aff, lia_aff)


def test_surfa_half_open_boundary_semantics():
    # Regression for surfa 0.6.3 interp.pyx: coords in [s-1, s) must stay valid and clamp to s-1.
    # For s=229 at vox=0.8 -> target=184, coord(183) = 228.25 in (228, 229).
    arr = np.ones((229, 8, 8), dtype=np.float32) * 7.0
    aff = np.diag([0.8, 1.0, 1.0, 1.0])
    resized, _ = resize_1mm_nearest(arr, aff, target_voxsize=1.0)
    assert resized.shape == (184, 8, 8)
    assert float(resized[0].max()) == 0.0  # coord(0) = -0.5 < 0 -> OOB
    assert float(resized[183].min()) == 7.0  # coord(183) = 228.25 < 229 -> valid, clamped to 228

    # Linear unconform must also keep coords in [s-1, s) clamped to boundary instead of filling 100.
    sdt = np.full((10, 10, 10), 5.0, dtype=np.float32)
    conf_aff = np.eye(4, dtype=np.float64)
    tgt_aff = np.eye(4, dtype=np.float64)
    tgt_aff[:3, 3] = [0.4, 0.4, 0.4]  # last target voxel at 9.4 in [9, 10)
    u_np = unconform_sdt_numpy(sdt, conf_aff, (10, 10, 10), tgt_aff, fill=100.0)
    u_pt = unconform_sdt_torch(torch.from_numpy(sdt), conf_aff, (10, 10, 10), tgt_aff, fill=100.0).numpy()
    assert float(u_np[9, 9, 9]) == 5.0
    assert float(u_pt[9, 9, 9]) == 5.0


def test_oblique_half_integer_tie_matches_3d_float32():
    # NIfTI float32 sform quantization at 0.8 mm + 18 deg yields ~2.5e-8 off-diagonal shear that
    # tips exact half-integer coords (4.5, 19.5, ...); separable fast path must defer to 3D order.
    from lossless_fast_synthstrip.geometry import _decompose_rotation_voxsize, _is_separable_nearest_exact

    th = np.deg2rad(18.0)
    rot = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = (rot @ np.diag([0.8, 0.9, 1.2])).astype(np.float32).astype(np.float64)
    aff[:3, 3] = np.array([-80.0, -100.0, -90.0], dtype=np.float32).astype(np.float64)
    shape = (229, 253, 158)
    r, vox = _decompose_rotation_voxsize(aff)
    tgt_shape = tuple(int(v) for v in np.ceil(vox * np.array(shape)))
    center = aff[:3, :3] @ (np.array(shape) / 2.0) + aff[:3, 3]
    tgt_aff = np.eye(4, dtype=np.float64)
    tgt_aff[:3, :3] = r
    tgt_aff[:3, 3] = center - tgt_aff[:3, :3] @ (np.array(tgt_shape) / 2.0)
    v32 = (np.linalg.inv(aff) @ tgt_aff).astype(np.float32)
    assert not _is_separable_nearest_exact(v32[:3, :3], v32[:3, 3], shape, tgt_shape)
