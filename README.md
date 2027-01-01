<p align="center"><img src="docs/figures/logo/banner.png" alt="" width="100%"></p>

# lossless-fast-synthstrip

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25866964.svg)](https://doi.org/10.5281/zenodo.25866964)

Drop-in, lossless accelerated FreeSurfer SynthStrip skull-stripping via exact polyphase skip-concat folding, fused Triton unpacking, fast affine/GPU geometry, and `cc3d` postprocessing.

## Install

```bash
pip install -e .
# Optional ~4x faster .nii.gz decompression/compression:
pip install -e ".[fast-io]"
```

Pretrained checkpoints (`synthstrip.1.pt` / `synthstrip.nocsf.1.pt`) are never bundled. Point `FREESURFER_HOME`, `LOSSLESS_SYNTHSTRIP_MODEL`, or `--model` at your FreeSurfer installation.

## Quick Start

### Python

```python
from lossless_fast_synthstrip import FastSynthStrip

engine = FastSynthStrip(device="cuda", precision="exact")  # exact | tf32 | bf16 | fp16

# Single NIfTI scan
res = engine.strip_file("T1w.nii.gz", out_path="brain.nii.gz", mask_path="mask.nii.gz")

# Multi-scan pipelined batch (batch_size=1 saturates A100 with zero shape-bucketing stalls)
records = engine.strip_batch(
    [{"image": f"sub-{i}.nii.gz", "out": f"brain-{i}.nii.gz", "mask": f"mask-{i}.nii.gz"} for i in range(64)],
    batch_size=1,
    io_workers=8,
    post_workers=8,
)
```

### CLI (drop-in `mri_synthstrip` flags)

```bash
# Single scan
lossless-fast-synthstrip -i T1w.nii.gz -o brain.nii.gz -m mask.nii.gz -g --precision exact

# Batch CSV/JSON/JSONL manifest (columns: image,out,mask[,sdt])
lossless-fast-synthstrip --manifest scans.csv -g --precision tf32 --workers 8
```

## Verified A100 & CPU Benchmarks (Real MRI, `synthstrip.1.pt`)

Measured on NVIDIA A100-SXM4-80GB (`PyTorch 2.14.0+cu130`) across 16 real T1w head MRI scans (1 mm LAS + native BIDS RAS, writing full `.nii.gz` brain + mask) against stock FreeSurfer 7.4.1 (`StripModel` + `surfa 0.6.3`):

| Benchmark | Stock FreeSurfer 7.4.1 | `lossless-fast-synthstrip` | Speedup | Mask Dice vs matched stock |
|---|---:|---:|---:|---:|
| Pure `256³` model (strict FP32) | 583.1 ms (7.00 GB) | 445.9 ms (5.79 GB, `exact`) | **1.31×** | `1.000000` (`max |ΔSDT| = 1.3–3.7e-5`) |
| Pure `256³` model (TF32 / BF16) | 115.6 ms (TF32 default) | 75.0 ms (`tf32`) / 41.0 ms (`bf16`) | **1.54× / 2.82×** (**7.8× / 14.2×** vs FP32) | `0.999990` / `0.99981` |
| End-to-end 16 scans (GPU, `exact`) | 1,106.1 ms/scan (TF32) | 316.4 ms/scan (`pipe bs=1`) | **3.50×** | `1.000000` (0 diff on 7/8 scans) |
| End-to-end 16 scans (GPU, `tf32`) | 1,106.1 ms/scan (TF32) | 113.7 ms/scan (`pipe bs=1`, 8.8/s) | **9.72×** | `0.999987–0.999994` |
| End-to-end 16 scans (GPU, `bf16`) | 1,106.1 ms/scan (TF32) | 110.1 ms/scan (`pipe bs=1`, 9.1/s) | **10.04×** | `0.99977–0.99986` |
| End-to-end CPU (32 cores, `exact`) | 2.67 s/scan | 1.41 s/scan | **1.89×** | `1.000000` |

Conforming matches `surfa 0.6.3` with **`0.0`** max intensity diff across all 8 native/1 mm T1w scans and all 4 verified anisotropic/oblique clinical grids (`0.8×0.9×1.2 mm` rotated `18°`, `1.2×1.2×2.0 mm` LPS, `0.75×0.75×1.5 mm` rotated `-12°`, and `0.9×1.1×3.0 mm` rotated `25°`: all 4 hit `Dice = 1.000000`, `0` mismatch voxels on 3/4 and `1 / 2.07M` border voxel on `rot18°`, `max |ΔSDT| ≤ 4.8e-5`).

| Read more | |
|---|---|
| [How it works](docs/how-it-works.md) | Algebraic derivation, geometry boundary rules, precision modes, and credits |
| [Citation](CITATION.cff) | CFF metadata citing both this package and Hoopes et al. (NeuroImage 2022) |

## License

MIT (`LICENSE`). See `THIRD_PARTY_LICENSES.md` for FreeSurfer SynthStrip attribution and checkpoint policy.
