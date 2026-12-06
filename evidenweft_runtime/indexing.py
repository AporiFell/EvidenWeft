"""Full-source and sampled D1-D6 indexing with real source clocks and independent dimension control."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from p1.core import Parameters
from .clock import frame_id, probe_source, raster_stream

ALL_DIMENSIONS = ("D1", "D2", "D3", "D4", "D5", "D6")


def resolve_visureach_runtime(runtime_root: str | Path | None = None) -> Path:
    """Locate the VisuReach offline runtime directory (python/ and vendor/P2_24)."""
    candidates: list[Path] = []
    if runtime_root is not None:
        candidates.append(Path(runtime_root))
    env_path = os.environ.get("EVIDENWEFT_VISUREACH_RUNTIME")
    if env_path:
        candidates.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.append(repo_root.parent / "dsh-visureach" / "video_observer_offline060")
    for cand in candidates:
        resolved = cand.resolve()
        if (resolved / "python").is_dir() and (resolved / "vendor" / "P2_24").is_dir():
            return resolved
    raise FileNotFoundError(
        "VisuReach runtime root (python/ and vendor/P2_24) not found; "
        "pass runtime_root or set EVIDENWEFT_VISUREACH_RUNTIME."
    )


def _attach_runtime_paths(runtime_root: Path) -> None:
    for entry in (str(runtime_root / "vendor" / "P2_24"), str(runtime_root / "python")):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def low_level_scan(
    video_path: str | Path,
    stream: dict,
    clock: list[dict],
    *,
    width: int = 320,
    parameters: Parameters | None = None,
) -> dict:
    """Compute adjacent grayscale MAD and 4x6 tile cues across the exact source clock."""
    params = parameters or Parameters()
    height = max(8, round(stream["height"] * width / stream["width"]))
    last = None
    receipts: list[dict] = []
    edges: list[dict] = []
    started = perf_counter()
    for row, bgr in zip(clock, raster_stream(video_path, (width, height), len(clock)), strict=True):
        current = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        receipts.append(dict(row))
        if last is not None:
            diff = cv2.absdiff(last, current).astype(np.float32) / 255.0
            tiles = [
                float(np.mean(tile))
                for strip in np.array_split(diff, 4)
                for tile in np.array_split(strip, 6, axis=1)
            ]
            raw = float(diff.mean())
            reasons = []
            if raw >= 0.065:
                reasons.append("global_raw_contrast")
            if max(tiles) >= params.pixel_change:
                reasons.append("local_tile_contrast")
            prev_row = clock[row["frame"] - 1]
            edges.append(
                {
                    "source_indices": [prev_row["frame"], row["frame"]],
                    "pts": [prev_row["pts"], row["pts"]],
                    "raw_mad": raw,
                    "tile_mad": tiles,
                    "cues": reasons,
                }
            )
        last = current
    return {
        "raster_count": len(receipts),
        "analysis_size": [width, height],
        "frames": receipts,
        "edges": edges,
        "seconds": perf_counter() - started,
        "cue_thresholds": {"global_raw_mad": 0.065, "max_tile_mad": params.pixel_change},
    }


def index_full_source(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    runtime_root: str | Path | None = None,
    disabled_dimensions: tuple[str, ...] | list[str] = (),
    fps_mode: str = "all_real_pts",
    sample_fps: float = 5.0,
    frame_limit: int = 0,
    window_seconds: int = 30,
    keep_analysis: bool = False,
) -> dict:
    """Index a source video with D1-D6 nominations over real source clocks (full or sampled)."""
    disabled = tuple(dict.fromkeys(disabled_dimensions))
    invalid = set(disabled) - set(ALL_DIMENSIONS)
    if invalid:
        raise ValueError(f"Unknown dimensions in disabled_dimensions: {sorted(invalid)}")
    if fps_mode not in ("all_real_pts", "sampled"):
        raise ValueError(f"fps_mode must be 'all_real_pts' or 'sampled', got {fps_mode!r}")

    video = Path(video_path).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    rt = resolve_visureach_runtime(runtime_root)
    _attach_runtime_paths(rt)

    import navigation as wave_module
    import resumable
    from if16_research import nominate as engine
    from if16_research.common import frame_key
    from if16_research.select import merge
    from if17_research.catalog import build_catalog
    from v05.engine import CFG

    started = perf_counter()
    stream, clock = probe_source(video)
    counts: Counter = Counter()
    forecasts: list[dict] = []

    if fps_mode == "all_real_pts":
        original_describe = resumable.describe
        original_nominate = resumable.nominate

        def full_describe(path, root, fps, limit, width, window, disabled=()):
            source, _ = original_describe(path, root, fps, limit, width, window, disabled)
            frames = [
                {
                    "sample": i,
                    "source_frame": row["frame"],
                    "pts": row["pts"],
                    "pts_time": str(row["seconds"]),
                    "t": row["seconds"],
                    "time_base": stream["time_base"],
                }
                for i, row in enumerate(clock)
            ]
            source = source | {"sampled_frame_count": len(frames), "sampling_downgrade": None}
            cache = root / "source.json"
            sig = json.loads(cache.read_text(encoding="utf-8"))["signature"] | {"study_mode": "C_all_real_pts"}
            resumable.atomic(cache, {"signature": sig, "source": source, "frames": frames})
            return source, frames

        def measured_nominate(frames, source, disabled=()):
            proposals, fg, pair = original_nominate(frames, source, disabled=disabled)
            counts["complete_nominator_calls"] += 1
            counts["adjacent_registration_and_residual_pairs"] += len(pair)
            for i, (frame, state) in enumerate(zip(frames, fg)):
                refs = [frames[r["sample"]] for r in state["comparisons"]]
                forecasts.append(
                    {
                        "pts": frame["pts"],
                        "sharpness": frame["sharpness"],
                        "neighborhood_state": state["state"],
                        "neighborhood_pts": [r["pts"] for r in refs],
                        "neighborhood_components": len(state["candidates"]),
                        "pair_from_pts": frames[i - 1]["pts"] if i in pair else None,
                        "pair": pair.get(i),
                    }
                )
            return proposals, fg, pair

        with patch.object(resumable, "describe", full_describe), patch.object(resumable, "nominate", measured_nominate):
            frames, source, proposals, window_count, resumed = resumable.scan(
                video, out, sample_fps, 0, CFG["width"], window_seconds, disabled
            )
    else:
        frames, source, proposals, window_count, resumed = resumable.scan(
            video, out, sample_fps, frame_limit, CFG["width"], window_seconds, disabled
        )

    library = merge(frames, source, proposals)
    native = {
        frame_key(source, row): {
            "source_path": str(video),
            "source_frame": row["source_frame"],
            "pts": row["pts"],
            "time_base": row["time_base"],
            "width": stream["width"],
            "height": stream["height"],
            "materialized": False,
        }
        for row in library
    }
    catalog_rows = build_catalog(library, source, native, out)
    nominated = {row["frame_id"] for row in catalog_rows}

    sampling_meta = (
        {"kind": "all_real_pts", "fps": None, "downgrade": None}
        if fps_mode == "all_real_pts"
        else {
            "kind": "sampled",
            "fps": sample_fps,
            "configured_limit": frame_limit,
            "applied_limit": frame_limit or None,
            "downgrade": source.get("sampling_downgrade"),
        }
    )
    wave_fps = (
        1.0 / float(np.median(np.diff([f["t"] for f in frames])))
        if fps_mode == "all_real_pts" and len(frames) > 1
        else sample_fps
    )
    wave = wave_module.build(catalog_rows, source, {"sampling": {"fps": wave_fps}})
    (out / "wave.json").write_text(json.dumps(wave, ensure_ascii=False), encoding="utf-8", newline="\n")

    analysis_dir = None
    if keep_analysis:
        analysis_dir = out / "analysis"
        analysis_dir.mkdir(exist_ok=True)
        for frame in frames:
            if frame_key(source, frame) in nominated and "image" in frame and Path(frame["image"]).is_file():
                copyfile(frame["image"], analysis_dir / f"{frame['source_frame']}.png")

    pool = [
        {
            "frame_id": frame_key(source, f),
            "source_frame": int(f["source_frame"]),
            "pts": int(f["pts"]),
            "seconds": float(f["t"]),
            "in_catalog": frame_key(source, f) in nominated,
        }
        for f in frames
    ]
    dim_counts: dict[str, int] = defaultdict(int)
    for row in catalog_rows:
        for nom in row["nominations"]:
            dim_counts[nom["dimension_id"]] += 1

    manifest = {
        "video_sha256": source["sha256"],
        "video_path": str(video),
        "bytes": video.stat().st_size,
        "probe": source["probe"],
        "time_base": source["time_base"],
        "start": source["start"],
        "end": source["end"],
        "source_frame_count": source["source_frame_count"],
        "duration_seconds": source["end"] - source["start"],
        "sampled_frame_count": len(frames),
        "catalog_frame_count": len(catalog_rows),
        "analysis_windows": window_count,
        "window_receipts_reused": resumed,
        "nomination_counts": dict(sorted(dim_counts.items())),
        "sampling": sampling_meta,
        "pool": pool,
        "catalog_path": str(out / "catalog.json"),
        "wave_path": str(out / "wave.json"),
        "wave_summary": {
            "points": len(wave["points"]),
            "cues": len(wave["cues"]),
            "unknown_intervals": len(wave["unknown_intervals"]),
        },
        "index_path": str(out / "index.json"),
        "analysis_path": str(analysis_dir) if analysis_dir else None,
        "disabled_dimensions": list(disabled),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    receipt = {
        "fps_mode": fps_mode,
        "source_sha256": source["sha256"],
        "time_base": source["time_base"],
        "source_frame_count": len(clock),
        "sampled_frame_count": len(frames),
        "catalogue_pts": [int(r["pts"]) for r in catalog_rows],
        "counts": dict(counts),
        "measurements": sorted(forecasts, key=lambda r: r["pts"]),
        "seconds": perf_counter() - started,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return manifest


def index_demand_source(
    video_path, out_dir, *, runtime_root, source_binding, dimensions, bounds_pts=None,
    cache_dir=None, include_wave=False, keep_analysis=False,
):
    """Project nominations from complete original windows onto the requested PTS."""
    from .demand import coverage, read_rasters, select_bounds, support_windows, write_json
    from .clock import frame_id
    from p1.core import quality

    _attach_runtime_paths(resolve_visureach_runtime(runtime_root))
    import navigation
    from if16_research.nominate import nominate
    from if16_research.select import merge
    from if17_research.catalog import build_catalog

    cv2.setNumThreads(1)
    stream, clock = source_binding
    dimensions = tuple(d for d in ALL_DIMENSIONS if d in dimensions)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    storage = Path(cache_dir) if cache_dir is not None else out
    lo, hi = select_bounds(clock, bounds_pts)
    windows = support_windows(clock, [lo, hi]) if dimensions else set()
    source = dict(stream, path=str(video_path), probe=stream, time_basis="source_pts_seconds",
                  sampled_frame_count=len(clock))
    f = [
        {"sample": r["frame"], "source_frame": r["frame"], "pts": r["pts"], "t": r["seconds"],
         "time_base": stream["time_base"]}
        for r in clock
    ]
    groups = defaultdict(list)
    for row in f:
        window = int(row["t"] // 30)
        if window in windows:
            groups[window].append(row)

    counts = Counter()
    combined = {d: [] for d in dimensions}
    supported = []
    observed = [r["pts"] for r in clock if lo <= r["pts"] <= hi]
    size = (320, max(8, round(stream["height"] * 320 / stream["width"])))
    analysis_dir = out / "analysis"
    if keep_analysis:
        analysis_dir.mkdir(exist_ok=True)
    for window, frames in groups.items():
        receipts = {d: storage / "nominations" / f"{window}-{d}.json" for d in dimensions}
        supported.extend(row["pts"] for row in frames)
        ordinals = [row["source_frame"] for row in frames]
        rows = {d: json.loads(path.read_text(encoding="utf-8")) for d, path in receipts.items() if path.is_file()}
        missing = [d for d in dimensions if d not in rows]
        visual = bool(set(missing) - {"D6"}) or keep_analysis
        rasters = {}
        counts["dimension_windows_reused"] += len(rows)
        if missing:
            if visual:
                rasters, decoded = read_rasters(video_path, size, ordinals, storage / "catalogue-pixels", pix_fmt="rgb24")
                counts["raster_emitted_by_decoder"] += decoded
            local = []
            for frame in frames:
                if visual:
                    bgr = cv2.cvtColor(rasters[frame["source_frame"]], cv2.COLOR_RGB2BGR)
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    local.append(frame | {"rgb": bgr, "gray": gray} | quality(gray))
                else:
                    local.append(frame)
            nominated, _, _ = nominate(local, source, requested=missing)
            for d in missing:
                rows[d] = [reason | {"sample": ordinals[reason["sample"]], "analysis_window": window}
                           for reason in nominated[d]]
                write_json(receipts[d], rows[d])
            counts["dimension_windows_computed"] += len(missing)
        for d in dimensions:
            combined[d].extend(reason for reason in rows[d] if lo <= f[reason["sample"]]["pts"] <= hi)
        if keep_analysis:
            wanted = sorted({reason["sample"] for records in rows.values() for reason in records
                             if lo <= f[reason["sample"]]["pts"] <= hi})
            if not rasters:
                rasters, decoded = read_rasters(video_path, size, wanted, storage / "catalogue-pixels", pix_fmt="rgb24")
                counts["raster_emitted_by_decoder"] += decoded
            for ordinal in wanted:
                if not cv2.imwrite(str(analysis_dir / f"{ordinal}.png"),
                                   cv2.cvtColor(rasters[ordinal], cv2.COLOR_RGB2BGR)):
                    raise OSError(f"Could not persist analysis raster {ordinal}")

    library = merge(f, source, combined)
    references = {r["frame_id"]: {
        "source_path": str(video_path), "source_frame": r["source_frame"], "pts": r["pts"],
        "time_base": stream["time_base"], "width": stream["width"], "height": stream["height"],
        "materialized": False,
    } for r in library}
    catalog = build_catalog(library, source, references, out)
    present = set(references)
    manifest = {
        "video_path": str(video_path), "video_sha256": stream["sha256"], "time_base": stream["time_base"],
        "start": stream["start"], "end": stream["end"], "probe": stream,
        "source_frame_count": len(clock), "sampled_frame_count": len(clock), "catalog_frame_count": len(catalog),
        "pool": [{"pts": r["pts"], "seconds": r["seconds"], "source_frame": r["frame"],
                  "frame_id": key, "in_catalog": key in present}
                 for r, key in zip(clock, (frame_id(stream["sha256"], r["frame"], r["pts"], stream["time_base"])
                                            for r in clock), strict=True)],
        "catalog_path": str(out / "catalog.json"), "analysis_path": str(analysis_dir) if keep_analysis else None,
    }
    if include_wave:
        wave_fps = 1 / float(np.median(np.diff([r["seconds"] for r in clock]))) if len(clock) > 1 else 5
        wave = navigation.build(catalog, source, {"sampling": {"fps": wave_fps}})
        write_json(out / "wave.json", wave)
    write_json(out / "manifest.json", manifest)
    return {"coverage": coverage([lo, hi], supported, observed, capabilities=list(dimensions)),
            "stage_counts": dict(counts), "catalog_frame_count": len(catalog)}
