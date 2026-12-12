"""Exact source binding and durable demand-computation units."""

from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import numpy as np

from .clock import dual_raster_stream, frame_id, probe_source, raster_stream


def write_bytes_atomic(path, payload: bytes):
    """Publish raw bytes atomically with fsync so partial writes are never visible."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.pending.", delete=False) as handle:
        pending = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, value):
    """Publish only fully encoded records, even when the worker is interrupted."""
    path = Path(path)
    text = json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if path.suffix == ".gz":
        import gzip
        payload = gzip.compress(text, compresslevel=1, mtime=0)
    else:
        payload = text
    write_bytes_atomic(path, payload)


def validate_roi_native(roi, width: int, height: int) -> list[int]:
    """Validate integer native [x, y, w, h] strictly inside stream bounds without clamping."""
    if (
        not isinstance(roi, (list, tuple))
        or len(roi) != 4
        or any(type(v) is not int for v in roi)
        or roi[0] < 0
        or roi[1] < 0
        or roi[2] < 1
        or roi[3] < 1
        or roi[0] + roi[2] > width
        or roi[1] + roi[3] > height
    ):
        raise ValueError(f"roi must be integer [x,y,width,height] inside {width}x{height}; coordinates are never clamped.")
    return [int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])]


def roi_to_analysis(roi, width: int, height: int, analysis_width: int = 320) -> dict:
    """Project validated native ROI [x, y, w, h] onto the analysis pixel grid."""
    rx, ry, rw, rh = validate_roi_native(roi, width, height)
    ah = max(8, round(height * analysis_width / width))
    sx = analysis_width / width
    sy = ah / height
    fx0, fy0, fw, fh = rx * sx, ry * sy, rw * sx, rh * sy
    ax0 = max(0, math.floor(fx0))
    ay0 = max(0, math.floor(fy0))
    ax1 = min(analysis_width, math.ceil(fx0 + fw))
    ay1 = min(ah, math.ceil(fy0 + fh))
    roi_digest = sha256(json.dumps([rx, ry, rw, rh, width, height, analysis_width]).encode("utf-8")).hexdigest()[:16]
    return {
        "roi_native_xywh": [rx, ry, rw, rh],
        "roi_analysis_xywh_float": [fx0, fy0, fw, fh],
        "roi_analysis_bounds": [ax0, ay0, ax1, ay1],
        "analysis_size": [analysis_width, ah],
        "native_size": [width, height],
        "roi_digest": roi_digest,
    }


def bind_source(video_path):
    """Bind the exact decoded frame clock without emitting analysis rasters."""
    stream, clock = probe_source(video_path)
    pool = [
        {"frame_id": frame_id(stream["sha256"], r["frame"], r["pts"], stream["time_base"]),
         "source_frame": r["frame"], "pts": r["pts"], "seconds": r["seconds"], "in_catalog": False}
        for r in clock
    ]
    return stream, clock, pool


def select_bounds(clock, bounds=None):
    """Inclusive exact-clock bounds. An empty selection stays explicitly empty."""
    if bounds is None:
        return [clock[0]["pts"], clock[-1]["pts"]]
    if len(bounds) != 2 or any(type(value) is not int for value in bounds) or bounds[0] > bounds[1]:
        raise ValueError("Expected ordered inclusive integer PTS bounds")
    return list(bounds)


def support_windows(clock, bounds, window_seconds=30):
    lo, hi = bounds
    return {int(r["seconds"] // window_seconds) for r in clock if lo <= r["pts"] <= hi}


def coverage(requested, supported, observed, **extra):
    return {
        "status": "computed" if observed else "no_source_pts",
        "requested_pts": requested,
        "output_pts": observed,
        "support_pts": supported,
        "outside_output": "uncomputed",
        **extra,
    }


def _load_pak_ordinals(fmt_dir: Path, wanted_set: set[int], h: int, w: int, nbytes: int, *, checked=False) -> dict[int, np.ndarray]:
    found: dict[int, np.ndarray] = {}
    if not wanted_set or not fmt_dir.is_dir():
        return found
    for idx_file in sorted(fmt_dir.glob("batch-*.idx.json")):
        if not wanted_set:
            break
        try:
            idx_doc = json.loads(idx_file.read_text(encoding="utf-8"))
            pak_file = fmt_dir / idx_doc["pak"]
            offsets = idx_doc["offsets"]
            if not pak_file.is_file() or idx_doc.get("frame_bytes") != nbytes:
                continue
            hits = [(int(k), int(offsets[k])) for k in list(offsets) if int(k) in wanted_set]
            if not hits:
                continue
            hits.sort(key=lambda item: item[1])
            with pak_file.open("rb") as fh:
                for ordinal, off in hits:
                    fh.seek(off)
                    raw = fh.read(nbytes)
                    if len(raw) != nbytes:
                        raise OSError("Truncated pak slice")
                    if checked and idx_doc.get("sha256", {}).get(str(ordinal)) != sha256(raw).hexdigest():
                        continue
                    found[ordinal] = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()
                    wanted_set.discard(ordinal)
        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
            idx_file.unlink(missing_ok=True)
    return found


def _save_pak_batch(fmt_dir: Path, arrays_by_ordinal: dict[int, np.ndarray], nbytes: int) -> None:
    if not arrays_by_ordinal:
        return
    from uuid import uuid4
    fmt_dir.mkdir(parents=True, exist_ok=True)
    tag = uuid4().hex[:12]
    pak_name = f"batch-{tag}.pak"
    pak_path = fmt_dir / pak_name
    tmp_pak = fmt_dir / f".{pak_name}.pending"
    offsets, hashes = {}, {}
    cursor = 0
    try:
        with tmp_pak.open("wb") as fh:
            for ordinal in sorted(arrays_by_ordinal):
                raw = np.ascontiguousarray(arrays_by_ordinal[ordinal]).tobytes()
                if len(raw) != nbytes:
                    raise OSError("Unexpected frame byte count")
                fh.write(raw)
                offsets[str(ordinal)] = cursor
                hashes[str(ordinal)] = sha256(raw).hexdigest()
                cursor += nbytes
            fh.flush()
            os.fsync(fh.fileno())
        tmp_pak.replace(pak_path)
    finally:
        tmp_pak.unlink(missing_ok=True)
    write_bytes_atomic(
        fmt_dir / f"batch-{tag}.idx.json",
        json.dumps({"pak": pak_name, "frame_bytes": nbytes, "offsets": offsets, "sha256": hashes}, separators=(",", ":")).encode("utf-8"),
    )


def read_rasters(
    video,
    size,
    ordinals,
    directory=None,
    *,
    pix_fmt="bgr24",
    shared_pool: dict | None = None,
    fallback_dirs: tuple[str | Path, ...] = (),
    dual_formats: bool = False,
    audit: dict | None = None,
    decoder=None,
):
    """Return exact analysis pixels from shared memory/batched-pak pool, decoding missing ordinals in a single FFmpeg pass."""
    if audit is not None:
        audit.update(memory=[], disk=[], decoder_output=[])
    if not ordinals:
        return {}, 0
    if pix_fmt not in ("bgr24", "rgb24"):
        raise ValueError(f"Unsupported pix_fmt {pix_fmt!r}")

    w, h = size
    nbytes = w * h * 3
    pool = shared_pool if shared_pool is not None else {}

    def _pool_get(fmt: str, ordinal: int):
        return pool.get((fmt, ordinal)) if (fmt, ordinal) in pool else (pool.get(ordinal) if fmt == "bgr24" and isinstance(pool.get(ordinal), np.ndarray) else None)

    def _pool_set(fmt: str, ordinal: int, arr: np.ndarray):
        pool[(fmt, ordinal)] = arr

    if directory is None and not fallback_dirs:
        missing = [i for i in ordinals if _pool_get(pix_fmt, i) is None]
        if audit is not None:
            audit.update(memory=sorted(set(ordinals)-set(missing)), decoder_output=missing)
        if missing:
            if dual_formats:
                for i, (rgb_arr, bgr_arr) in zip(missing, dual_raster_stream(video, size, len(missing), ordinals=missing), strict=True):
                    _pool_set("rgb24", i, rgb_arr)
                    _pool_set("bgr24", i, bgr_arr)
            else:
                for i, img in zip(missing, raster_stream(video, size, len(missing), pix_fmt=pix_fmt, ordinals=missing), strict=True):
                    _pool_set(pix_fmt, i, img)
        return {i: _pool_get(pix_fmt, i) for i in ordinals}, len(missing)

    candidate_roots = [Path(directory)] if directory is not None else []
    candidate_roots.extend(Path(p) for p in fallback_dirs if p is not None)

    # Check exact format on memory & disk first (legacy .raw + batched .pak)
    need_from_disk = {i for i in ordinals if _pool_get(pix_fmt, i) is None}
    if audit is not None:
        audit["memory"] = sorted(set(ordinals)-need_from_disk)
    for root in candidate_roots:
        if not need_from_disk:
            break
        fmt_dir = root / pix_fmt
        # 1) Batched pak lookup
        for k, arr in _load_pak_ordinals(fmt_dir, need_from_disk, h, w, nbytes, checked=decoder is not None).items():
            _pool_set(pix_fmt, k, arr)
        # 2) Legacy per-frame .raw lookup
        if decoder is None and need_from_disk and fmt_dir.is_dir():
            for i in list(need_from_disk):
                raw_file = fmt_dir / f"{i}.raw"
                if raw_file.is_file():
                    _pool_set(pix_fmt, i, np.fromfile(raw_file, dtype=np.uint8).reshape(h, w, 3))
                    need_from_disk.discard(i)

    missing = sorted(need_from_disk)
    if audit is not None:
        audit.update(disk=sorted(set(ordinals)-need_from_disk-set(audit["memory"])), decoder_output=missing)
    if missing:
        if dual_formats and directory is not None:
            new_rgb: dict[int, np.ndarray] = {}
            new_bgr: dict[int, np.ndarray] = {}
            for i, (rgb_arr, bgr_arr) in zip(missing, dual_raster_stream(video, size, len(missing), ordinals=missing), strict=True):
                _pool_set("rgb24", i, rgb_arr)
                _pool_set("bgr24", i, bgr_arr)
                new_rgb[i] = rgb_arr
                new_bgr[i] = bgr_arr
            _save_pak_batch(Path(directory) / "rgb24", new_rgb, nbytes)
            _save_pak_batch(Path(directory) / "bgr24", new_bgr, nbytes)
        elif directory is not None:
            new_fmt: dict[int, np.ndarray] = {}
            for i, img in zip(missing, (decoder or raster_stream)(video, size, len(missing), pix_fmt=pix_fmt, ordinals=missing), strict=True):
                _pool_set(pix_fmt, i, img)
                new_fmt[i] = img
            _save_pak_batch(Path(directory) / pix_fmt, new_fmt, nbytes)
        else:
            for i, img in zip(missing, raster_stream(video, size, len(missing), pix_fmt=pix_fmt, ordinals=missing), strict=True):
                _pool_set(pix_fmt, i, img)

    return {i: _pool_get(pix_fmt, i) for i in ordinals}, len(missing)
