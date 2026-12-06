"""Exact source binding and durable demand-computation units."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import gzip
import json
import os

import numpy as np

from .clock import frame_id, probe_source, raster_stream


def write_json(path, value):
    """Publish only fully encoded records, even when the worker is interrupted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(pending, "wt", encoding="utf-8") as handle:
            json.dump(value, handle, separators=(",", ":"), allow_nan=False)
        with pending.open("r+b") as handle:
            os.fsync(handle.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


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


def read_rasters(video, size, ordinals, directory=None, *, pix_fmt="bgr24"):
    """Return exact analysis pixels and the number newly emitted by FFmpeg."""
    if not ordinals:
        return {}, 0
    if directory is None:
        decoded = raster_stream(video, size, len(ordinals), pix_fmt=pix_fmt, ordinals=ordinals)
        return dict(zip(ordinals, decoded, strict=True)), len(ordinals)

    directory = Path(directory) / pix_fmt
    directory.mkdir(parents=True, exist_ok=True)
    missing = [i for i in ordinals if not (directory / f"{i}.raw").is_file()]
    if missing:
        # Verify the decoder's final status before publishing any raster of this batch.
        with NamedTemporaryFile(dir=directory) as staging:
            for image in raster_stream(video, size, len(missing), pix_fmt=pix_fmt, ordinals=missing):
                staging.write(image.tobytes())
            staging.seek(0)
            for i in missing:
                with NamedTemporaryFile(dir=directory, delete=False) as pending:
                    path = Path(pending.name)
                    pending.write(staging.read(size[0] * size[1] * 3))
                path.replace(directory / f"{i}.raw")
    return {
        i: np.fromfile(directory / f"{i}.raw", dtype=np.uint8).reshape(size[1], size[0], 3)
        for i in ordinals
    }, len(missing)
