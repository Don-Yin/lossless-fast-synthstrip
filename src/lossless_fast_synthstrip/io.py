"""Fast atomic NIfTI I/O with optional Intel ISA-L (``isal.igzip``) acceleration."""

from __future__ import annotations

import gzip
import io
import os
import threading
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np

try:
    from isal import igzip as _FAST_GZIP  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional acceleration
    _FAST_GZIP = None


def fast_gzip_available() -> bool:
    return _FAST_GZIP is not None


def load_nifti(path: str | Path) -> tuple[nib.Nifti1Image, np.ndarray, np.ndarray]:
    """Load a NIfTI volume in a single decompression pass, returning ``(img, float32_data, affine)``.

    Uses ``isal.igzip`` (~4x faster gzip inflate) when installed, falling back transparently
    to standard ``nibabel`` loading otherwise.
    """
    p = Path(path)
    if _FAST_GZIP is not None and p.name.endswith(".gz"):
        with _FAST_GZIP.open(p, "rb") as fh:
            raw = fh.read()
        img = cast(nib.Nifti1Image, nib.Nifti1Image.from_bytes(raw))
    else:
        img = cast(nib.Nifti1Image, nib.load(str(p)))
    data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    affine = np.asarray(img.affine, dtype=np.float64)
    return img, data, affine


def save_nifti_atomic(
    image: nib.Nifti1Image,
    destination: str | Path,
    *,
    compresslevel: int = 1,
) -> Path:
    """Atomically write ``.nii`` or ``.nii.gz`` using ``isal.igzip`` when available."""
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".nii.gz" if dest.name.endswith(".gz") else ".nii"
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp{suffix}")
    try:
        if suffix == ".nii.gz":
            raw_bytes = image.to_bytes()
            opener: Any = _FAST_GZIP.open if _FAST_GZIP is not None else gzip.open
            with opener(tmp, "wb", compresslevel=int(compresslevel)) as gz:
                gz.write(raw_bytes)
        else:
            buf = io.BytesIO()
            image.to_file_map({"image": nib.FileHolder(fileobj=buf)})
            tmp.write_bytes(buf.getvalue())
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


__all__ = ["fast_gzip_available", "load_nifti", "save_nifti_atomic"]
