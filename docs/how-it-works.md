# How `lossless-fast-synthstrip` Works

`lossless-fast-synthstrip` accelerates every stage of FreeSurfer 7.4.1 `mri_synthstrip` while preserving the original pretrained checkpoints (`synthstrip.1.pt` and `synthstrip.nocsf.1.pt`) and exact `surfa 0.6.3` geometry, normalization, resampling, and connected-component semantics.

## 1. Exact `PolyphaseSkipConv3d` Identity (Model Core)

At every one of the six decoder upsampling junctions, stock `mri_synthstrip` computes:

```text
y = LeakyReLU(Conv3d(cat([Upsample2x_nearest(x_low), h_skip]), [W_up, W_skip], b))
```

Because `Conv3d` is linear across input channels and `Upsample2x_nearest(x_low)` repeats each `(d, h, w)` voxel into a `2x2x2` cube, splitting the `3x3x3` kernel along input channels yields an exact algebraic identity:

```text
y = LeakyReLU(Polyphase2x2x2Conv3d(x_low, Fold(W_up)) + Conv3d(h_skip, W_skip, b))
```

where `Fold(W_up)` contracts `W_up` from `(C_out, C_up, 3, 3, 3)` into `(8 * C_out, C_up, 2, 2, 2)` once at model load time.

- **Exactness:** `< 1e-12` in FP64 and `< 5e-6` in FP32 across the full 7-level U-Net.
- **FLOPs:** Cuts upsampled-branch multiply-adds by `27/8` (`3.375x`).
- **Memory traffic:** Eliminates all six full/half-resolution `Upsample` allocations and all six `torch.cat` copies (~5.4 GB saved across one `256^3` pass).
- **Triton fusion:** On CUDA, `_unpack_add_lrelu_kernel` uses 64-bit indexing over NDHWC (`channels_last_3d`) tensors to unpack the 8 polyphase outputs, add `Conv3d(h_skip, W_skip, b)`, and apply `LeakyReLU(0.2)` in place with zero full-resolution temporary tensor.
- **Dead skip removal:** Stock `mri_synthstrip` initializes `x_history = [x]` and pops six times out of seven entries, pinning the input tensor for the whole pass. `FastStripModel` drops that unused entry and releases every skip tensor as soon as its decoder level consumes it.

## 2. Exact `surfa 0.6.3` Geometry Without Slow Cython Overhead

- **`reorient_to_lia`:** Single transpose + slice-flip with exact FreeSurfer origin update (`affine[:3, 3] -= affine[:3, i] * (N_i - 1)`).
- **`resize_1mm_nearest`:** Uses the exact `surfa.ImageGeometry` center definition (`vox2world @ [shape/2, 1]`) and notices that orthogonal affines produce a strictly diagonal `vox2vox` matrix, enabling separable 1D indexing (~100x faster than 3D interpolation) with strict `[0, N-1]` bounds and half-up nearest rounding.
- **`fast_bbox_gt_zero`:** Scans slices inward from the six outer faces instead of calling `np.nonzero(data > 0)`, eliminating ~240 MB of temporary index arrays.
- **`reshape_centered`:** Single-allocation exact pad/crop matching `surfa.Volume.reshape`.
- **`fast_percentile_99`:** Computes the exact linear 99th percentile by partitioning only positive voxels when padded zeros fall below the 99th-percentile rank (0-bit identical to `np.percentile(x, 99, method="linear")`).

## 3. Three-Tier Unconforming + Compact GPU D2H Transfer

Stock `surfa.Volume.resample_like` only skips interpolation when source and target rotations match identically, so 1 mm isotropic RAS/LPS scans falsely trigger slow Cython trilinear interpolation when mapping back from conformed LIA space.

1. **Tier 1 (Signed-permutation + integer shift):** Detects any axis permutation, sign flip, and integer shift within `1e-5`. Runs as a zero-interpolation slice/flip/permute on GPU or CPU (0-bit exact, `< 1 ms`).
2. **Tier 2 (GPU oblique/anisotropic trilinear):** Slabbed `F.grid_sample(mode="bilinear", align_corners=True)` with exact strict `[0, N-1]` out-of-bounds masking filled with `100.0` (`< 1e-5` vs `surfa` Cython trilinear, `~2 ms` on A100).
3. **Tier 3 (CPU oblique/anisotropic fallback):** `scipy.ndimage.affine_transform(order=1, mode="constant", cval=100.0)`.

When only the brain mask or stripped image is requested (`return_sdt=False`), thresholding `sdt < border` runs on GPU before D2H transfer, reducing PCIe traffic by `4x` (`uint8` instead of `float32`).

## 4. 0-Bit Exact `cc3d` Largest Component & Hole Filling

Stock `surfa.connected_component_mask(k=1, fill=True)` runs `scipy.ndimage.label` + `scipy.ndimage.binary_fill_holes` across the full `256^3` grid (~400 ms). `fast_largest_cc_fill` crops to the tight foreground bounding box, extracts the largest 6-connected component via binary `cc3d`, pads the tight component box by 1 background voxel on all six faces (unifying all exterior background, including boundary-touching cavities, into one 6-connected component anchored at `(0, 0, 0)`), and runs one binary `cc3d` pass (~15 ms, **27x faster**, 0-bit identical).

## 5. Multi-Scan Pipeline (`strip_batch`)

`strip_batch` overlaps NIfTI decompression (`isal.igzip` when installed, else fast `gzip` level 1) and conforming on CPU prefetch workers, shape-buckets ready volumes into pinned-memory GPU micro-batches, and dispatches `cc3d` postprocessing and atomic NIfTI writes to bounded post-workers so host RAM stays flat even across tens of thousands of scans.

## Precision Modes

| Mode | Numerical guarantee | Typical use |
|---|---|---|
| `exact` (default) | FP32 (`allow_tf32=False`), `< 5e-6` SDT diff, `1.0000` mask Dice | Drop-in lossless reproduction of stock FreeSurfer 7.4.1 |
| `tf32` | FP32 with Ampere+ TensorCore TF32 | High-throughput GPU processing with near-identical masks |
| `bf16` | CUDA `bfloat16` autocast | Maximum A100/H100 throughput |
| `fp16` | CUDA `float16` autocast | Maximum V100/T4 throughput |

## Credits & Weights Policy

Model architecture and pretrained checkpoints originate from FreeSurfer SynthStrip (Hoopes et al., *NeuroImage* 206, 2022, 119474). This package contains MIT-licensed clean-room code only and never redistributes FreeSurfer checkpoints; supply your own FreeSurfer installation (`$FREESURFER_HOME/models/synthstrip.1.pt`) or pass `--model`.
