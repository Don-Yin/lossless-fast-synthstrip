"""High-throughput single-scan and multi-scan SynthStrip inference runner."""

from __future__ import annotations

import os
import platform
import queue
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import nibabel as nib
import numpy as np
import torch

from .geometry import (
    ConformedVolume,
    conform_volume,
    fast_largest_cc_fill,
    unconform_sdt_numpy,
    unconform_sdt_torch,
)
from .io import load_nifti, save_nifti_atomic
from .model import FastStripModel

PrecisionMode = Literal["exact", "tf32", "bf16", "fp16"]

SYNTHSTRIP_V1_SHA256 = "37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33"
SYNTHSTRIP_NOCSF_V1_SHA256 = "62bf01137c45b5f0cc04d59dbaed5b9ac138b3f25b766c062a7c1a0d696ecb28"


@dataclass
class StripResult:
    """Result of skull-stripping a 3D or 4D MRI volume."""

    mask: np.ndarray
    stripped: np.ndarray | None = None
    sdt: np.ndarray | None = None
    conformed_shape: tuple[int, int, int] = (0, 0, 0)
    timings: dict[str, float] = field(default_factory=dict)


def resolve_weights_path(
    model_path: str | Path | None = None,
    *,
    no_csf: bool = False,
) -> Path:
    """Locate a local FreeSurfer SynthStrip v1 checkpoint (weights are never bundled)."""
    if model_path is not None:
        p = Path(model_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"SynthStrip weights not found: {p}")
        return p

    filename = "synthstrip.nocsf.1.pt" if no_csf else "synthstrip.1.pt"
    candidates: list[Path] = []
    env_model = os.environ.get("LOSSLESS_SYNTHSTRIP_MODEL")
    if env_model:
        candidates.append(Path(env_model).expanduser())
    fs_home = os.environ.get("FREESURFER_HOME")
    if fs_home:
        candidates.append(Path(fs_home).expanduser() / "models" / filename)
    candidates.extend(
        [
            Path("/usr/local/software/freesurfer/7.4.1/models") / filename,
            Path("/usr/local/freesurfer/models") / filename,
            Path("/opt/freesurfer/models") / filename,
        ]
    )
    apps_fs = Path("/Applications/freesurfer")
    if apps_fs.is_dir():
        for child in sorted(apps_fs.iterdir(), reverse=True):
            candidates.append(child / "models" / filename)

    for cand in candidates:
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        f"Could not find {filename}. Set FREESURFER_HOME, LOSSLESS_SYNTHSTRIP_MODEL, or pass --model / model_path."
    )


def _apply_strip_mask(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    fill_val = min(0.0, float(np.min(data))) if data.size else 0.0
    out = data.copy()
    out[mask == 0] = fill_val
    return out


def _write_strip_outputs(
    header: nib.Nifti1Header,
    affine: np.ndarray,
    *,
    out_path: str | Path | None = None,
    stripped: np.ndarray | None = None,
    mask_path: str | Path | None = None,
    mask: np.ndarray | None = None,
    sdt_path: str | Path | None = None,
    sdt: np.ndarray | None = None,
    compresslevel: int = 1,
) -> None:
    if out_path is not None and stripped is not None:
        out_img = nib.Nifti1Image(stripped.astype(np.float32, copy=False), affine, header.copy())
        out_img.set_data_dtype(np.float32)
        save_nifti_atomic(out_img, out_path, compresslevel=compresslevel)
    if mask_path is not None and mask is not None:
        mask_hdr = header.copy()
        mask_hdr.set_data_dtype(np.uint8)
        save_nifti_atomic(nib.Nifti1Image(mask.astype(np.uint8, copy=False), affine, mask_hdr), mask_path, compresslevel=compresslevel)
    if sdt_path is not None and sdt is not None:
        sdt_hdr = header.copy()
        sdt_hdr.set_data_dtype(np.float32)
        save_nifti_atomic(nib.Nifti1Image(sdt.astype(np.float32, copy=False), affine, sdt_hdr), sdt_path, compresslevel=compresslevel)


class FastSynthStrip:
    """Drop-in accelerated FreeSurfer SynthStrip v1 skull-stripping engine.

    Precision modes:
    - ``"exact"``: FP32 without TF32 (exact numerical & mask parity with stock FreeSurfer 7.4.1).
    - ``"tf32"``: FP32 with Ampere+ TensorCore TF32 enabled (~2x faster GPU convs).
    - ``"bf16"``: CUDA bfloat16 autocast (~3x faster GPU convs, Dice >= 0.9998).
    - ``"fp16"``: CUDA float16 autocast (for pre-Ampere GPUs).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        no_csf: bool = False,
        device: str | torch.device = "auto",
        precision: PrecisionMode = "exact",
        channels_last: bool = True,
        polyphase_skip: bool = True,
        compile_model: bool = False,
        slab_full_res: bool | Literal["auto"] = "auto",
        gpu_unconform: bool = True,
    ) -> None:
        if precision not in ("exact", "tf32", "bf16", "fp16"):
            raise ValueError(f"Unsupported precision={precision!r}; expected exact|tf32|bf16|fp16")
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.precision: PrecisionMode = precision
        self.channels_last = bool(channels_last)
        self.polyphase_skip = bool(polyphase_skip)
        self.gpu_unconform = bool(gpu_unconform and self.device.type == "cuda")
        self.weights_path = resolve_weights_path(model_path, no_csf=no_csf)

        if slab_full_res == "auto":
            use_slab = self.device.type == "cpu" and platform.system() == "Darwin"
        else:
            use_slab = bool(slab_full_res)

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            allow_tf32 = self.precision != "exact"
            torch.backends.cudnn.allow_tf32 = allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32

        self.model = FastStripModel.from_checkpoint(
            self.weights_path,
            device=self.device,
            channels_last=self.channels_last,
            polyphase_skip=self.polyphase_skip,
            slab_full_res=use_slab,
        )
        self._compiled_model: Any = None
        if compile_model and self.device.type == "cuda":
            self._compiled_model = torch.compile(self.model, mode="default")

    def _autocast_ctx(self):
        if self.device.type == "cuda" and self.precision == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if self.device.type == "cuda" and self.precision == "fp16":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _forward_tensor(self, batch_5d: torch.Tensor) -> torch.Tensor:
        if self.device.type == "cuda":
            allow_tf32 = self.precision != "exact"
            torch.backends.cudnn.allow_tf32 = allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        runner = self._compiled_model if self._compiled_model is not None else self.model
        with torch.inference_mode(), self._autocast_ctx():
            try:
                out = runner(batch_5d)
            except torch.cuda.OutOfMemoryError:
                if self.model.slab_full_res:
                    raise
                torch.cuda.empty_cache()
                self.model.slab_full_res = True
                out = self.model(batch_5d)
        return out.float() if out.dtype != torch.float32 else out

    def _to_device_batch(self, arr_5d: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(arr_5d)
        if self.device.type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        return x

    def _predict_single_conformed(
        self,
        conformed: ConformedVolume,
        *,
        border: float,
        return_sdt: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, float, float]:
        t_gpu0 = time.perf_counter()
        x = self._to_device_batch(conformed.data[np.newaxis, np.newaxis])
        sdt_gpu = self._forward_tensor(x)[0, 0]

        if self.gpu_unconform and not return_sdt:
            raw_mask_t = unconform_sdt_torch(
                sdt_gpu,
                conformed.affine,
                conformed.src_shape,
                conformed.src_affine,
                fill=100.0,
                threshold=float(border),
            )
            raw_mask = raw_mask_t.cpu().numpy()
            del sdt_gpu, raw_mask_t
            t_gpu1 = time.perf_counter()
            t_post0 = t_gpu1
            mask = fast_largest_cc_fill(raw_mask).astype(np.uint8, copy=False)
            t_post1 = time.perf_counter()
            return mask, None, t_gpu1 - t_gpu0, t_post1 - t_post0

        if self.gpu_unconform and return_sdt:
            sdt_unconf_t = unconform_sdt_torch(
                sdt_gpu,
                conformed.affine,
                conformed.src_shape,
                conformed.src_affine,
                fill=100.0,
                threshold=None,
            )
            sdt_unconf = sdt_unconf_t.cpu().numpy()
            del sdt_gpu, sdt_unconf_t
            t_gpu1 = time.perf_counter()
            t_post0 = t_gpu1
            mask = fast_largest_cc_fill(sdt_unconf < float(border)).astype(np.uint8, copy=False)
            t_post1 = time.perf_counter()
            return mask, sdt_unconf, t_gpu1 - t_gpu0, t_post1 - t_post0

        sdt_np = sdt_gpu.cpu().numpy()
        del sdt_gpu
        t_gpu1 = time.perf_counter()
        t_post0 = t_gpu1
        sdt_unconf = unconform_sdt_numpy(
            sdt_np,
            conformed.affine,
            conformed.src_shape,
            conformed.src_affine,
            fill=100.0,
        )
        mask = fast_largest_cc_fill(sdt_unconf < float(border)).astype(np.uint8, copy=False)
        t_post1 = time.perf_counter()
        return mask, (sdt_unconf if return_sdt else None), t_gpu1 - t_gpu0, t_post1 - t_post0

    def strip_array(
        self,
        data: np.ndarray,
        affine: np.ndarray,
        *,
        border: float = 1.0,
        return_stripped: bool = True,
        return_sdt: bool = False,
    ) -> StripResult:
        """Skull-strip a 3D or 4D volume in memory with exact FreeSurfer SynthStrip semantics."""
        arr = np.asarray(data)
        aff = np.asarray(affine, dtype=np.float64)
        if arr.ndim == 3:
            t0 = time.perf_counter()
            conformed = conform_volume(arr, aff)
            t_conf = time.perf_counter() - t0
            mask, sdt, t_inf, t_post = self._predict_single_conformed(
                conformed, border=border, return_sdt=return_sdt
            )
            stripped = _apply_strip_mask(arr, mask) if return_stripped else None
            return StripResult(
                mask=mask,
                stripped=stripped,
                sdt=sdt,
                conformed_shape=cast(tuple[int, int, int], conformed.data.shape),
                timings={"conform_s": t_conf, "infer_s": t_inf, "post_s": t_post},
            )
        if arr.ndim == 4:
            masks = []
            sdts = []
            t_conf = t_inf = t_post = 0.0
            last_shape: tuple[int, int, int] = (0, 0, 0)
            for f_idx in range(arr.shape[3]):
                t0 = time.perf_counter()
                conformed = conform_volume(arr[..., f_idx], aff)
                t_conf += time.perf_counter() - t0
                last_shape = cast(tuple[int, int, int], conformed.data.shape)
                m_f, s_f, dt_inf, dt_post = self._predict_single_conformed(
                    conformed, border=border, return_sdt=return_sdt
                )
                t_inf += dt_inf
                t_post += dt_post
                masks.append(m_f)
                if return_sdt and s_f is not None:
                    sdts.append(s_f)
            mask = np.stack(masks, axis=3)
            sdt_all = np.stack(sdts, axis=3) if return_sdt else None
            stripped = _apply_strip_mask(arr, mask) if return_stripped else None
            return StripResult(
                mask=mask,
                stripped=stripped,
                sdt=sdt_all,
                conformed_shape=last_shape,
                timings={"conform_s": t_conf, "infer_s": t_inf, "post_s": t_post},
            )
        raise ValueError(f"Expected 3D or 4D volume, got shape {arr.shape}")

    def strip_file(
        self,
        input_path: str | Path,
        *,
        out_path: str | Path | None = None,
        mask_path: str | Path | None = None,
        sdt_path: str | Path | None = None,
        border: float = 1.0,
        compresslevel: int = 1,
    ) -> StripResult:
        """Load a NIfTI scan, skull-strip it, and atomically write any requested outputs."""
        t0 = time.perf_counter()
        img, data, affine = load_nifti(input_path)
        t_load = time.perf_counter() - t0

        res = self.strip_array(
            data,
            affine,
            border=border,
            return_stripped=out_path is not None,
            return_sdt=sdt_path is not None,
        )
        t_s0 = time.perf_counter()
        _write_strip_outputs(
            img.header,
            affine,
            out_path=out_path,
            stripped=res.stripped,
            mask_path=mask_path,
            mask=res.mask,
            sdt_path=sdt_path,
            sdt=res.sdt,
            compresslevel=compresslevel,
        )
        res.timings["load_s"] = t_load
        res.timings["save_s"] = time.perf_counter() - t_s0
        return res

    def strip_batch(
        self,
        items: Iterable[dict[str, Any]],
        *,
        border: float = 1.0,
        batch_size: int = 1,
        io_workers: int = 4,
        post_workers: int = 4,
        compresslevel: int = 1,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Pipelined, shape-bucketed, bounded-RAM multi-scan skull-stripping engine.

        Each item in ``items`` is a dict with keys:
        - ``image`` (required): input NIfTI path
        - ``out`` (optional): output stripped NIfTI path
        - ``mask`` (optional): output binary mask NIfTI path
        - ``sdt`` (optional): output SDT NIfTI path
        """
        job_list = list(items)
        if not job_list:
            return []

        eff_batch = max(1, int(batch_size))
        eff_io = max(1, int(io_workers))
        eff_post = max(1, int(post_workers))
        max_inflight = max(eff_batch * 2 + 2, eff_io + 2)

        ready_q: queue.Queue[Any] = queue.Queue(maxsize=max_inflight)
        post_q: queue.Queue[Any] = queue.Queue(maxsize=max_inflight)
        sentinel = object()
        errors: list[BaseException] = []
        results: list[dict[str, Any] | None] = [None] * len(job_list)
        err_lock = threading.Lock()

        def record_err(exc: BaseException) -> None:
            with err_lock:
                errors.append(exc)

        def _load_one(idx: int, item: dict[str, Any]) -> None:
            try:
                t0 = time.perf_counter()
                img, data, affine = load_nifti(item["image"])
                t_load = time.perf_counter() - t0
                if data.ndim != 3:
                    # 4D volumes bypass shape-bucketed 3D batching and run via strip_file directly
                    ready_q.put(("4d", idx, item, img, data, affine, t_load))
                    return
                t1 = time.perf_counter()
                conformed = conform_volume(data, affine)
                t_conf = time.perf_counter() - t1
                keep_data = data if item.get("out") is not None else None
                ready_q.put(("3d", idx, item, img.header.copy(), keep_data, affine, conformed, t_load, t_conf))
            except BaseException as exc:
                record_err(exc)

        def _producer() -> None:
            try:
                with ThreadPoolExecutor(max_workers=eff_io) as pool:
                    futs = [pool.submit(_load_one, idx, item) for idx, item in enumerate(job_list)]
                    for fut in futs:
                        fut.result()
            except BaseException as exc:
                record_err(exc)
            finally:
                ready_q.put(sentinel)

        def _save_one(payload: tuple[Any, ...]) -> None:
            try:
                idx, item, header, orig_data, affine, raw_mask_or_sdt, is_sdt, t_load, t_conf, t_inf = payload
                t_p0 = time.perf_counter()
                if is_sdt:
                    sdt_np = raw_mask_or_sdt
                    mask = fast_largest_cc_fill(sdt_np < float(border)).astype(np.uint8, copy=False)
                else:
                    sdt_np = None
                    mask = fast_largest_cc_fill(raw_mask_or_sdt).astype(np.uint8, copy=False)
                t_post = time.perf_counter() - t_p0

                t_s0 = time.perf_counter()
                stripped = _apply_strip_mask(orig_data, mask) if (item.get("out") is not None and orig_data is not None) else None
                _write_strip_outputs(
                    header,
                    affine,
                    out_path=item.get("out"),
                    stripped=stripped,
                    mask_path=item.get("mask"),
                    mask=mask,
                    sdt_path=item.get("sdt"),
                    sdt=sdt_np,
                    compresslevel=compresslevel,
                )
                t_save = time.perf_counter() - t_s0

                rec = {
                    "index": idx,
                    "image": str(item["image"]),
                    "mask_voxels": int(np.count_nonzero(mask)),
                    "timings": {
                        "load_s": t_load,
                        "conform_s": t_conf,
                        "infer_s": t_inf,
                        "post_s": t_post,
                        "save_s": t_save,
                    },
                }
                results[idx] = rec
                if progress_callback is not None:
                    progress_callback(rec)
            except BaseException as exc:
                record_err(exc)

        def _post_consumer() -> None:
            with ThreadPoolExecutor(max_workers=eff_post) as pool:
                pending_futs = []
                while True:
                    payload = post_q.get()
                    if payload is sentinel:
                        break
                    pending_futs.append(pool.submit(_save_one, payload))
                    # Bound queued futures so completed payloads release memory promptly
                    if len(pending_futs) >= eff_post * 2:
                        pending_futs.pop(0).result()
                for fut in pending_futs:
                    fut.result()

        prod_thread = threading.Thread(target=_producer, daemon=True)
        post_thread = threading.Thread(target=_post_consumer, daemon=True)
        prod_thread.start()
        post_thread.start()

        pending_by_shape: dict[tuple[int, int, int], list[tuple[Any, ...]]] = {}
        producer_done = False

        def _run_bucket(bucket: list[tuple[Any, ...]]) -> None:
            t_inf0 = time.perf_counter()
            if len(bucket) == 1:
                arr_5d = bucket[0][6].data[np.newaxis, np.newaxis]
            else:
                arr_5d = np.stack([b[6].data for b in bucket], axis=0)[:, None, ...]
            sdt_batch = self._forward_tensor(self._to_device_batch(arr_5d))

            n_b = len(bucket)
            for b_i, entry in enumerate(bucket):
                _, idx, item, header, orig_data, affine, conformed, t_load, t_conf = entry
                want_sdt = item.get("sdt") is not None
                sdt_3d = sdt_batch[b_i, 0]
                if self.gpu_unconform:
                    out_dev = unconform_sdt_torch(
                        sdt_3d,
                        conformed.affine,
                        conformed.src_shape,
                        conformed.src_affine,
                        fill=100.0,
                        threshold=None if want_sdt else float(border),
                    )
                    out_host = out_dev.cpu().numpy()
                    del out_dev
                    is_sdt = want_sdt
                else:
                    sdt_host = sdt_3d.cpu().numpy()
                    out_host = unconform_sdt_numpy(
                        sdt_host,
                        conformed.affine,
                        conformed.src_shape,
                        conformed.src_affine,
                        fill=100.0,
                    )
                    is_sdt = True
                t_inf = (time.perf_counter() - t_inf0) / float(n_b)
                post_q.put((idx, item, header, orig_data, affine, out_host, is_sdt, t_load, t_conf, t_inf))
            del sdt_batch

        try:
            while not producer_done or pending_by_shape:
                # Non-blocking drain of any already-prefetched items to maximize batching without stalling
                while not producer_done:
                    try:
                        msg = ready_q.get(block=not pending_by_shape)
                    except queue.Empty:
                        break
                    if msg is sentinel:
                        producer_done = True
                        break
                    if msg[0] == "4d":
                        _, idx, item, img, data, affine, t_load = msg
                        res = self.strip_array(
                            data,
                            affine,
                            border=border,
                            return_stripped=item.get("out") is not None,
                            return_sdt=item.get("sdt") is not None,
                        )
                        _write_strip_outputs(
                            img.header,
                            affine,
                            out_path=item.get("out"),
                            stripped=res.stripped,
                            mask_path=item.get("mask"),
                            mask=res.mask,
                            sdt_path=item.get("sdt"),
                            sdt=res.sdt,
                            compresslevel=compresslevel,
                        )
                        rec = {
                            "index": idx,
                            "image": str(item["image"]),
                            "mask_voxels": int(np.count_nonzero(res.mask)),
                            "timings": {"load_s": t_load, **res.timings},
                        }
                        results[idx] = rec
                        if progress_callback is not None:
                            progress_callback(rec)
                        continue

                    shape_key = cast(tuple[int, int, int], msg[6].data.shape)
                    bucket = pending_by_shape.setdefault(shape_key, [])
                    bucket.append(msg)
                    if len(bucket) >= eff_batch:
                        batch_items = bucket[:eff_batch]
                        del bucket[:eff_batch]
                        if not bucket:
                            del pending_by_shape[shape_key]
                        _run_bucket(batch_items)
                        break

                # Flush the largest waiting bucket so the GPU never sits idle waiting for an exact shape match
                if pending_by_shape:
                    best_shape = max(pending_by_shape, key=lambda k: len(pending_by_shape[k]))
                    bucket = pending_by_shape[best_shape]
                    batch_items = bucket[:eff_batch]
                    del bucket[:eff_batch]
                    if not bucket:
                        del pending_by_shape[best_shape]
                    _run_bucket(batch_items)
        finally:
            post_q.put(sentinel)
            prod_thread.join()
            post_thread.join()

        if errors:
            raise errors[0]
        return [r for r in results if r is not None]


def strip_volume(
    data: np.ndarray,
    affine: np.ndarray,
    *,
    model_path: str | Path | None = None,
    no_csf: bool = False,
    device: str | torch.device = "auto",
    precision: PrecisionMode = "exact",
    border: float = 1.0,
    return_stripped: bool = True,
    return_sdt: bool = False,
) -> StripResult:
    """One-shot functional API for skull-stripping an in-memory 3D/4D NumPy volume."""
    engine = FastSynthStrip(
        model_path=model_path,
        no_csf=no_csf,
        device=device,
        precision=precision,
    )
    return engine.strip_array(
        data,
        affine,
        border=border,
        return_stripped=return_stripped,
        return_sdt=return_sdt,
    )


def strip_file(
    input_path: str | Path,
    *,
    out_path: str | Path | None = None,
    mask_path: str | Path | None = None,
    sdt_path: str | Path | None = None,
    model_path: str | Path | None = None,
    no_csf: bool = False,
    device: str | torch.device = "auto",
    precision: PrecisionMode = "exact",
    border: float = 1.0,
    compresslevel: int = 1,
) -> StripResult:
    """One-shot functional API for skull-stripping a single NIfTI file."""
    engine = FastSynthStrip(
        model_path=model_path,
        no_csf=no_csf,
        device=device,
        precision=precision,
    )
    return engine.strip_file(
        input_path,
        out_path=out_path,
        mask_path=mask_path,
        sdt_path=sdt_path,
        border=border,
        compresslevel=compresslevel,
    )


def strip_batch(
    items: Iterable[dict[str, Any]],
    *,
    model_path: str | Path | None = None,
    no_csf: bool = False,
    device: str | torch.device = "auto",
    precision: PrecisionMode = "exact",
    border: float = 1.0,
    batch_size: int = 1,
    io_workers: int = 4,
    post_workers: int = 4,
    compresslevel: int = 1,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """One-shot functional API for high-throughput multi-scan skull-stripping."""
    engine = FastSynthStrip(
        model_path=model_path,
        no_csf=no_csf,
        device=device,
        precision=precision,
    )
    return engine.strip_batch(
        items,
        border=border,
        batch_size=batch_size,
        io_workers=io_workers,
        post_workers=post_workers,
        compresslevel=compresslevel,
        progress_callback=progress_callback,
    )


__all__ = [
    "FastSynthStrip",
    "PrecisionMode",
    "SYNTHSTRIP_NOCSF_V1_SHA256",
    "SYNTHSTRIP_V1_SHA256",
    "StripResult",
    "resolve_weights_path",
    "strip_batch",
    "strip_file",
    "strip_volume",
]
