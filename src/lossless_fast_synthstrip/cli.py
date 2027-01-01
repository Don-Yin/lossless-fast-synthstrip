"""Drop-in CLI for ``lossless-fast-synthstrip`` (compatible with ``mri_synthstrip`` flags)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

from .runner import FastSynthStrip, PrecisionMode


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        if not isinstance(obj, list):
            raise ValueError("JSON manifest must be a list of objects")
        return obj
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        items: list[dict[str, Any]] = []
        for row in reader:
            cleaned = {k: (v if v != "" else None) for k, v in row.items()}
            if not cleaned.get("image"):
                raise ValueError(f"Manifest row missing 'image' column: {row}")
            items.append(cleaned)
        return items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lossless-fast-synthstrip",
        description="Lossless, drop-in accelerated FreeSurfer SynthStrip skull-stripping.",
    )
    parser.add_argument("-i", "--image", metavar="FILE", help="Input NIfTI image to skull-strip.")
    parser.add_argument("-o", "--out", metavar="FILE", help="Save stripped image to path.")
    parser.add_argument("-m", "--mask", metavar="FILE", help="Save binary brain mask to path.")
    parser.add_argument("--sdt", metavar="FILE", help="Save continuous signed distance transform to path.")
    parser.add_argument(
        "--manifest",
        metavar="FILE",
        help="Batch CSV/JSON/JSONL manifest with columns: image,out,mask[,sdt].",
    )
    parser.add_argument("-g", "--gpu", action="store_true", help="Run inference on CUDA GPU.")
    parser.add_argument("-b", "--border", default=1.0, type=float, help="Mask border threshold in mm (default: 1.0).")
    parser.add_argument("--no-csf", action="store_true", help="Use synthstrip.nocsf.1.pt weights.")
    parser.add_argument("--model", metavar="FILE", help="Explicit path to SynthStrip .pt checkpoint.")
    parser.add_argument(
        "--precision",
        default="exact",
        choices=("exact", "tf32", "bf16", "fp16"),
        help="Inference precision mode (default: exact FP32).",
    )
    parser.add_argument("--batch-size", default=1, type=int, help="Batch size for --manifest mode (default: 1).")
    parser.add_argument("--workers", default=4, type=int, help="I/O and postproc worker threads for --manifest.")
    parser.add_argument("--compresslevel", default=1, type=int, help="Gzip compression level (1-9, default: 1).")
    parser.add_argument("--no-polyphase", action="store_true", help="Disable polyphase skip folding (debugging).")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.manifest is None and args.image is None:
        parser.error("Provide either -i/--image or --manifest.")
    if args.manifest is None and not (args.out or args.mask or args.sdt):
        parser.error("Provide at least one of -o/--out, -m/--mask, or --sdt.")

    device = "cuda" if args.gpu else "cpu"
    engine = FastSynthStrip(
        model_path=args.model,
        no_csf=bool(args.no_csf),
        device=device,
        precision=args.precision,  # type: ignore[arg-type]
        polyphase_skip=not bool(args.no_polyphase),
        compile_model=bool(args.compile),
    )

    t0 = time.perf_counter()
    if args.manifest is not None:
        items = _load_manifest(Path(args.manifest))
        recs = engine.strip_batch(
            items,
            border=args.border,
            batch_size=args.batch_size,
            io_workers=args.workers,
            post_workers=args.workers,
            compresslevel=args.compresslevel,
        )
        dt = time.perf_counter() - t0
        rate = len(recs) / dt if dt > 0 else 0.0
        print(
            f"lossless-fast-synthstrip: {len(recs)} scans on {engine.device} "
            f"({engine.precision}) in {dt:.2f}s ({rate:.2f} scans/s)"
        )
        return 0

    res = engine.strip_file(
        args.image,
        out_path=args.out,
        mask_path=args.mask,
        sdt_path=args.sdt,
        border=args.border,
        compresslevel=args.compresslevel,
    )
    dt = time.perf_counter() - t0
    print(
        f"lossless-fast-synthstrip: {args.image} -> {res.conformed_shape} "
        f"on {engine.device} ({engine.precision}) in {dt:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
