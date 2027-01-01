<p align="center"><img src="docs/figures/logo/banner.png" alt="" width="100%"></p>

# lossless-fast-synthstrip

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25866964.svg)](https://doi.org/10.5281/zenodo.25866964)

**Drop-in FreeSurfer SynthStrip skull-stripping: 3.5× faster with matching masks (at most 13 voxels differ), or 10× faster at Dice ≥ 0.9997.**

[![The public BrainWeb T1 head enters SynthStrip's U-Net. A folded kernel reads 8 coarse voxels instead of 27 copies, and its eight small outputs interlace voxel by voxel into the fine skip branch. The mask flips back to the scan's grid without resampling, a pocket is filled, and seven axial slices lose their skull: 0 of 2,042,170 voxels differ from original.](docs/assets/mechanism-flow.gif)](docs/assets/mechanism-flow.png)

## Install and run

Uses the SynthStrip checkpoint from your own FreeSurfer (`$FREESURFER_HOME`, or `--model FILE`); weights are never bundled.

```bash
pip install -e ".[fast-io]"   # fast-io: about 4× faster .nii.gz reading and writing

lossless-fast-synthstrip -i T1w.nii.gz -o brain.nii.gz -m mask.nii.gz -g         # mri_synthstrip flags
lossless-fast-synthstrip --manifest scans.csv -g --precision tf32 --workers 8    # columns: image,out,mask
```

```python
from lossless_fast_synthstrip import FastSynthStrip

engine = FastSynthStrip(device="cuda", precision="exact")  # exact | tf32 | bf16 | fp16
engine.strip_file("T1w.nii.gz", out_path="brain.nii.gz", mask_path="mask.nii.gz")
```

## Speed and agreement with original

![Left: original SynthStrip takes 1,106 ms per scan on an A100, of which the network is 82 ms; lossless-fast-synthstrip takes 316 ms (exact), 114 ms (tf32) and 110 ms (bf16). Right: mask Dice against original for every verified case.](docs/assets/synthstrip-benchmark.png)

| A100, 16 head scans | ms per scan | Speedup | Lowest mask Dice |
|:---|---:|---:|---:|
| original FreeSurfer 7.4.1 | 1,106 | 1.00× | reference |
| `exact` (default) | 316 | **3.50×** | 0.999996 (10 of 12 cases identical) |
| `tf32` | 114 | **9.72×** | 0.999987 |
| `bf16` | 110 | **10.04×** | 0.99977 |

| Read more | |
|:---|:---|
| [How it works](docs/how-it-works.md) | Kernel folding, geometry, component filling and precision modes |
| [Benchmarks](docs/how-it-works.md#benchmarks) | Network-only, CPU and memory results, and every parity case |
| [Third-party licences](THIRD_PARTY_LICENSES.md) | FreeSurfer SynthStrip attribution and checkpoint policy |
| [Citation](CITATION.cff) | Cite this package and Hoopes et al., *NeuroImage* 2022 |

## Citation

```bibtex
@software{yin2027losslessfastsynthstrip,
  author    = {Yin, Don},
  title     = {{lossless-fast-synthstrip}: Lossless, Drop-In Accelerated FreeSurfer SynthStrip Skull-Stripping},
  year      = {2027},
  publisher = {Zenodo},
  version   = {0.1.0},
  doi       = {10.5281/zenodo.25866964},
  url       = {https://github.com/Don-Yin/lossless-fast-synthstrip}
}
```

Please also cite the original FreeSurfer SynthStrip paper (Hoopes et al., *NeuroImage* 260, 2022, 119474).

Released under the [MIT License](LICENSE).
