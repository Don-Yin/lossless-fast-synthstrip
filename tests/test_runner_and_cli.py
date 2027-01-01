"""End-to-end tests for FastSynthStrip runner, batch pipeline, CLI, and lazy imports."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from lossless_fast_synthstrip.cli import main as cli_main
from lossless_fast_synthstrip.model import StripModel
from lossless_fast_synthstrip.runner import FastSynthStrip


def _make_dummy_checkpoint(path: Path) -> Path:
    torch.manual_seed(0)
    stock = StripModel()
    # Bias final conv to -5.0 so predicted SDT is cleanly negative inside head, positive outside
    with torch.no_grad():
        for p in stock.parameters():
            p.mul_(0.01)
        assert stock.remaining[-1].conv.bias is not None
        stock.remaining[-1].conv.bias.fill_(-2.0)
    torch.save({"model_state_dict": stock.state_dict()}, path)
    return path


def _write_synthetic_nifti(path: Path, shape: tuple[int, int, int] = (72, 80, 68), seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    data = np.zeros(shape, dtype=np.float32)
    data[12:-12, 14:-14, 10:-10] = rng.uniform(20.0, 200.0, size=(shape[0] - 24, shape[1] - 28, shape[2] - 20))
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = [-shape[0] / 2.0, -shape[1] / 2.0, -shape[2] / 2.0]
    nib.save(nib.Nifti1Image(data, aff), str(path))
    return path


def test_lazy_import_keeps_torch_unloaded():
    code = (
        "import sys, lossless_fast_synthstrip as lfs\n"
        "assert 'torch' not in sys.modules\n"
        "assert callable(lfs.fast_largest_cc_fill)\n"
        "assert 'torch' not in sys.modules\n"
    )
    res = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert res.returncode == 0


def test_runner_single_batch_and_cli_end_to_end(tmp_path: Path):
    ckpt = _make_dummy_checkpoint(tmp_path / "synthstrip.1.pt")
    scan1 = _write_synthetic_nifti(tmp_path / "s1.nii.gz", (72, 80, 68), seed=1)
    scan2 = _write_synthetic_nifti(tmp_path / "s2.nii.gz", (72, 80, 68), seed=2)

    # Single-file API on CPU (use slab_full_res=False for fast small test)
    engine = FastSynthStrip(ckpt, device="cpu", precision="exact", slab_full_res=False)
    out1 = tmp_path / "s1_brain.nii.gz"
    mask1 = tmp_path / "s1_mask.nii.gz"
    sdt1 = tmp_path / "s1_sdt.nii.gz"
    res1 = engine.strip_file(scan1, out_path=out1, mask_path=mask1, sdt_path=sdt1)
    assert out1.is_file() and mask1.is_file() and sdt1.is_file()
    assert res1.mask.shape == (72, 80, 68)
    assert int(res1.mask.sum()) > 0

    # Batch API with batch_size=2 must match single-file masks identically!
    b_out1 = tmp_path / "b1_brain.nii.gz"
    b_mask1 = tmp_path / "b1_mask.nii.gz"
    b_mask2 = tmp_path / "b2_mask.nii.gz"
    recs = engine.strip_batch(
        [
            {"image": scan1, "out": b_out1, "mask": b_mask1},
            {"image": scan2, "mask": b_mask2},
        ],
        batch_size=2,
        io_workers=2,
        post_workers=2,
    )
    assert len(recs) == 2
    m_single = np.asarray(nib.load(str(mask1)).dataobj)
    m_batch = np.asarray(nib.load(str(b_mask1)).dataobj)
    assert np.array_equal(m_single, m_batch)

    # CLI single + CLI manifest smoke test
    cli_mask = tmp_path / "cli_mask.nii.gz"
    rc = cli_main(["-i", str(scan1), "-m", str(cli_mask), "--model", str(ckpt)])
    assert rc == 0
    assert np.array_equal(m_single, np.asarray(nib.load(str(cli_mask)).dataobj))

    manifest = tmp_path / "manifest.csv"
    m_cli_b = tmp_path / "cli_b_mask.nii.gz"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "out", "mask"])
        w.writerow([str(scan1), "", str(m_cli_b)])
    rc2 = cli_main(["--manifest", str(manifest), "--model", str(ckpt), "--batch-size", "1", "--workers", "1"])
    assert rc2 == 0
    assert np.array_equal(m_single, np.asarray(nib.load(str(m_cli_b)).dataobj))
