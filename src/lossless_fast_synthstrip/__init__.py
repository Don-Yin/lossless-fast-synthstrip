"""Lossless, drop-in accelerated FreeSurfer SynthStrip skull-stripping.

Uses PEP 562 lazy attribute loading so metadata and pure-NumPy geometry helpers never
trigger an eager ``import torch`` on network filesystems.
"""

from __future__ import annotations

from importlib import import_module

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Pure-NumPy / cc3d geometry & NIfTI I/O (zero torch import)
    "ConformedVolume": (".geometry", "ConformedVolume"),
    "SignedPermPlan": (".geometry", "SignedPermPlan"),
    "conform_volume": (".geometry", "conform_volume"),
    "detect_signed_perm_shift": (".geometry", "detect_signed_perm_shift"),
    "fast_bbox_gt_zero": (".geometry", "fast_bbox_gt_zero"),
    "fast_largest_cc_fill": (".geometry", "fast_largest_cc_fill"),
    "fast_percentile_99": (".geometry", "fast_percentile_99"),
    "reorient_to_lia": (".geometry", "reorient_to_lia"),
    "reshape_centered": (".geometry", "reshape_centered"),
    "resize_1mm_nearest": (".geometry", "resize_1mm_nearest"),
    "unconform_sdt_numpy": (".geometry", "unconform_sdt_numpy"),
    "unconform_sdt_torch": (".geometry", "unconform_sdt_torch"),
    "fast_gzip_available": (".io", "fast_gzip_available"),
    "load_nifti": (".io", "load_nifti"),
    "save_nifti_atomic": (".io", "save_nifti_atomic"),
    # PyTorch / Triton accelerated SynthStrip U-Net & runner
    "ConvBlock": (".model", "ConvBlock"),
    "FastStripModel": (".model", "FastStripModel"),
    "PolyphaseSkipConv3d": (".model", "PolyphaseSkipConv3d"),
    "StripModel": (".model", "StripModel"),
    "fold_nearest_weight_channel_fastest": (".model", "fold_nearest_weight_channel_fastest"),
    "FastSynthStrip": (".runner", "FastSynthStrip"),
    "PrecisionMode": (".runner", "PrecisionMode"),
    "SYNTHSTRIP_NOCSF_V1_SHA256": (".runner", "SYNTHSTRIP_NOCSF_V1_SHA256"),
    "SYNTHSTRIP_V1_SHA256": (".runner", "SYNTHSTRIP_V1_SHA256"),
    "StripResult": (".runner", "StripResult"),
    "resolve_weights_path": (".runner", "resolve_weights_path"),
    "strip_batch": (".runner", "strip_batch"),
    "strip_file": (".runner", "strip_file"),
    "strip_volume": (".runner", "strip_volume"),
}


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        value = getattr(import_module(mod_name, __name__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *_LAZY_EXPORTS.keys()])


__all__ = sorted(["__version__", *_LAZY_EXPORTS.keys()])
