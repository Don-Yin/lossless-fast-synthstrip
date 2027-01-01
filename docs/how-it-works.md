# How `lossless-fast-synthstrip` Works

`lossless-fast-synthstrip` accelerates every stage of FreeSurfer 7.4.1 `mri_synthstrip` while preserving the original pretrained checkpoints (`synthstrip.1.pt` and `synthstrip.nocsf.1.pt`) and exact `surfa 0.6.3` geometry, normalization, resampling, and connected-component semantics.

On an A100 the network is only 82 ms of the 1,106 ms the original version spends per scan; the rest is loading, conforming, unconforming, component filling and saving. So geometry, component filling and file handling are accelerated as well as the network.

[![The public BrainWeb T1 head, the folded kernel, the interlaced voxel block, the flip, the filled pocket and the stripped brain](assets/mechanism-flow.png)](assets/mechanism-flow.png)

## 1. Exact `PolyphaseSkipConv3d` Identity (Model Core)

At every one of the six decoder upsampling junctions, original `mri_synthstrip` computes:

```text
y = LeakyReLU(Conv3d(cat([Upsample2x_nearest(x_low), h_skip]), [W_up, W_skip], b))
```

Because `Conv3d` is linear across input channels and `Upsample2x_nearest(x_low)` repeats each `(d, h, w)` voxel into a `2x2x2` cube, splitting the `3x3x3` kernel along input channels yields an exact algebraic identity:

```text
y = LeakyReLU(Polyphase2x2x2Conv3d(x_low, Fold(W_up)) + Conv3d(h_skip, W_skip, b))
```

where `Fold(W_up)` contracts `W_up` from `(C_out, C_up, 3, 3, 3)` into `(8 * C_out, C_up, 2, 2, 2)` once at model load time. In the figure, `x` is `x_low`, `s` is `h_skip`, `W̃` is `Fold(W_up)`, and *interlace* is the 8-phase unpack.

- **Why it folds:** after nearest upsampling, the 27 voxels under a `3x3x3` kernel hold only 8 distinct values, so weights that read the same value can be summed first.
- **Exactness:** unit tests require `< 1e-12` in FP64 and `< 5e-6` in FP32 on small synthetic volumes. On real MRI the FP32 distance map stays within `4.8e-5` of the original version in 11 of 12 cases (see [Benchmarks](#benchmarks)).
- **FLOPs:** Cuts upsampled-branch multiply-adds by `27/8` (`3.375x`).
- **Memory traffic:** Eliminates all six full/half-resolution `Upsample` allocations and all six `torch.cat` copies (~5.4 GB saved across one `256^3` pass).
- **Triton fusion:** On CUDA, `_unpack_add_lrelu_kernel` uses 64-bit indexing over NDHWC (`channels_last_3d`) tensors to unpack the 8 polyphase outputs, add `Conv3d(h_skip, W_skip, b)`, and apply `LeakyReLU(0.2)` in place with zero full-resolution temporary tensor.
- **Dead skip removal:** original `mri_synthstrip` initializes `x_history = [x]` and pops six times out of seven entries, pinning the input tensor for the whole pass. `FastStripModel` drops that unused entry and releases every skip tensor as soon as its decoder level consumes it.

## 2. Exact `surfa 0.6.3` Geometry Without Slow Cython Overhead

- **`reorient_to_lia`:** Single transpose + slice-flip with exact FreeSurfer origin update (`affine[:3, 3] -= affine[:3, i] * (N_i - 1)`).
- **`resize_1mm_nearest`:** Uses the exact `surfa.ImageGeometry` center definition (`vox2world @ [shape/2, 1]`) and notices that orthogonal affines produce a strictly diagonal `vox2vox` matrix, enabling separable 1D indexing (~100x faster than 3D interpolation) with strict `[0, N-1]` bounds and half-up nearest rounding.
- **`fast_bbox_gt_zero`:** Scans slices inward from the six outer faces instead of calling `np.nonzero(data > 0)`, eliminating ~240 MB of temporary index arrays.
- **`reshape_centered`:** Single-allocation exact pad/crop matching `surfa.Volume.reshape`.
- **`fast_percentile_99`:** Computes the exact linear 99th percentile by partitioning only positive voxels when padded zeros fall below the 99th-percentile rank (0-bit identical to `np.percentile(x, 99, method="linear")`).

## 3. Three-Tier Unconforming + Compact GPU D2H Transfer

original `surfa.Volume.resample_like` only skips interpolation when source and target rotations match identically, so 1 mm isotropic RAS/LPS scans falsely trigger slow Cython trilinear interpolation when mapping back from conformed LIA space.

1. **Tier 1 (Signed-permutation + integer shift):** Detects any axis permutation, sign flip, and integer shift within `1e-5`. Runs as a zero-interpolation slice/flip/permute on GPU or CPU (0-bit exact, `< 1 ms`).
2. **Tier 2 (GPU oblique/anisotropic trilinear):** Slabbed `F.grid_sample(mode="bilinear", align_corners=True)` with exact strict `[0, N-1]` out-of-bounds masking filled with `100.0` (`< 1e-5` vs `surfa` Cython trilinear, `~2 ms` on A100).
3. **Tier 3 (CPU oblique/anisotropic fallback):** `scipy.ndimage.affine_transform(order=1, mode="constant", cval=100.0)`.

When only the brain mask or stripped image is requested (`return_sdt=False`), thresholding `sdt < border` runs on GPU before D2H transfer, reducing PCIe traffic by `4x` (`uint8` instead of `float32`).

## 4. 0-Bit Exact `cc3d` Largest Component & Hole Filling

original `surfa.connected_component_mask(k=1, fill=True)` runs `scipy.ndimage.label` + `scipy.ndimage.binary_fill_holes` across the full `256^3` grid (~400 ms). `fast_largest_cc_fill` crops to the tight foreground bounding box, extracts the largest 6-connected component via binary `cc3d`, pads the tight component box by 1 background voxel on all six faces (unifying all exterior background, including boundary-touching cavities, into one 6-connected component anchored at `(0, 0, 0)`), and runs one binary `cc3d` pass (~15 ms, **27x faster**, 0-bit identical).

## 5. Multi-Scan Pipeline (`strip_batch`)

`strip_batch` overlaps NIfTI decompression (`isal.igzip` when installed with `pip install -e ".[fast-io]"`, about 4x faster, else fast `gzip` level 1) and conforming on CPU prefetch workers, shape-buckets ready volumes into pinned-memory GPU micro-batches, and dispatches `cc3d` postprocessing and atomic NIfTI writes to bounded post-workers so host RAM stays flat even across tens of thousands of scans.

```python
records = engine.strip_batch(
    [{"image": f"sub-{i}.nii.gz", "out": f"brain-{i}.nii.gz", "mask": f"mask-{i}.nii.gz"} for i in range(64)],
    batch_size=1,
    io_workers=8,
    post_workers=8,
)
```

Keep `batch_size=1` on an A100: no scan waits for another of the same shape (`bf16`: 110 ms per scan, against 182 ms with `batch_size=2`). The command line takes the same jobs as a CSV, JSON or JSONL manifest with columns `image,out,mask[,sdt]`.

The checkpoint is found through `--model` (or `model_path`), then `LOSSLESS_SYNTHSTRIP_MODEL`, then `$FREESURFER_HOME/models`, then the usual FreeSurfer install folders.

## Precision Modes

| Mode | Numerical guarantee | Typical use |
|---|---|---|
| `exact` (default) | FP32 (`allow_tf32=False`), mask Dice `≥ 0.999996` | Drop-in lossless reproduction of original FreeSurfer 7.4.1 |
| `tf32` | FP32 with Ampere+ TensorCore TF32, mask Dice `≥ 0.999987` | High-throughput GPU processing with near-identical masks |
| `bf16` | CUDA `bfloat16` autocast, mask Dice `≥ 0.99977` | Maximum A100/H100 throughput |
| `fp16` | CUDA `float16` autocast | Maximum V100/T4 throughput |

## Benchmarks

Measured on one NVIDIA A100-SXM4-80GB (PyTorch 2.14.0+cu130, 32 CPU cores) with `synthstrip.1.pt`, against original FreeSurfer 7.4.1 (`StripModel` + `surfa 0.6.3`). `exact` is compared with the original version in strict FP32, `tf32` and `bf16` with the original version at its TF32 default.

| Benchmark | original | `lossless-fast-synthstrip` | Speedup |
|---|---:|---:|---:|
| Network only, `256³`, strict FP32 | 583.1 ms (6,998 MiB) | 445.9 ms (5,792 MiB, `exact`) | 1.31× |
| Network only, `256³`, `tf32` | 115.6 ms (TF32) | 75.0 ms | 1.54× (7.8× vs strict FP32) |
| Network only, `256³`, `bf16` | 115.6 ms (TF32) | 41.0 ms | 2.82× (14.2× vs strict FP32) |
| End to end, 16 scans, `exact` | 1,106.1 ms/scan (TF32) | 316.4 ms/scan (3.2 scans/s) | 3.50× |
| End to end, 16 scans, `tf32` | 1,106.1 ms/scan (TF32) | 113.7 ms/scan (8.8 scans/s) | 9.72× |
| End to end, 16 scans, `bf16` | 1,106.1 ms/scan (TF32) | 110.1 ms/scan (9.1 scans/s) | 10.04× |
| End to end, CPU (32 cores), 2 scans, `exact` | 2.67 s/scan | 1.41 s/scan | 1.89× |

Network-only rows use one random `256³` volume. End-to-end times read a `.nii.gz` head scan and write the full `.nii.gz` brain and mask. The original version runs one scan after another; `strip_batch` overlaps the stages, so its time cannot be split by stage.

| original stage | load | conform | network | unconform | components | save |
|---|---:|---:|---:|---:|---:|---:|
| ms per scan | 98.6 | 229.5 | 81.7 | 114.2 | 276.1 | 305.7 |

**Mask parity.** Eight T1w scans (four 1 mm LAS, four native 1 mm RAS), and one of them resampled onto four anisotropic grids. Conformed intensities match `surfa 0.6.3` with `0.0` maximum difference in all 12 cases. `tf32` and `bf16` were measured on the eight scans only.

| Case | Voxels that differ, `exact` | Largest distance-map difference, `exact` (mm) | `tf32` | `bf16` |
|---|---:|---:|---:|---:|
| 1 mm LAS, four scans | 0, 0, 0, 0 | `1.3e-5` to `2.0e-5` | 33 to 48 | 502 to 796 |
| 1 mm RAS, four scans | 0, 13, 0, 0 | `1.4e-5` to `3.7e-5`; `1.2e-3` in the 13-voxel scan | 21 to 29 | 554 to 649 |
| `0.8×0.9×1.2 mm`, rotated `18°` | 1 (of 2.07 million) | `4.8e-5` | | |
| `1.2×1.2×2.0 mm`, LPS | 0 | `3.8e-5` | | |
| `0.75×0.75×1.5 mm`, rotated `-12°` | 0 | `3.9e-5` | | |
| `0.9×1.1×3.0 mm`, rotated `25°` | 0 | `4.2e-5` | | |

The 13-voxel scan is also the only case whose conformed header differs from the original version by more than `1e-5` (`7.5e-4`).

## The figure's data

The head is [BrainWeb](https://brainweb.bic.mni.mcgill.ca/brainweb/)'s simulated normal T1 volume (1 mm, no noise, no intensity non-uniformity), which is public and in MNI space. Each map is a tensor from the released checkpoint on that head, on the sagittal plane `x = 1 mm`, at the last upsampling junction (output channel 7 of 0 to 15). On CPU in FP32, the original version and `exact` agree within `1.2e-5` there and within `2.2e-5` in the distance map. Component filling changes 365 voxels, 253 of them in the magnified pocket, and the final masks are identical: 0 of 2,042,170 voxels differ.

## Credits & Weights Policy

Model architecture and pretrained checkpoints originate from FreeSurfer SynthStrip (Hoopes et al., *NeuroImage* 260, 2022, 119474). This package contains MIT-licensed clean-room code only and never redistributes FreeSurfer checkpoints; supply your own FreeSurfer installation (`$FREESURFER_HOME/models/synthstrip.1.pt`) or pass `--model`.
