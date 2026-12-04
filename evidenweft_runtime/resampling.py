"""Cross-dimension resampling, sparse sequence recomputation, and context-bound A -> B measurement."""

from collections import defaultdict
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from p1.core import Parameters, pair_metrics, quality
from .clock import probe_source, raster_stream
from .indexing import ALL_DIMENSIONS, _attach_runtime_paths, resolve_visureach_runtime


def _pt(frame_id: str) -> int:
    return int(frame_id.split(":")[2])


def _by_window(frames: list[dict], window_seconds: int = 30) -> dict[int, list[dict]]:
    groups: dict[int, list[dict]] = defaultdict(list)
    for row in frames:
        groups[int(row["t"] // window_seconds)].append(row)
    return dict(groups)


def perform_exact_clock(
    engine,
    source_meta: dict,
    frames: list[dict],
    maximum_gap: float,
    *,
    disabled_dimensions: tuple[str, ...] | list[str] = (),
) -> tuple[dict[int, dict], dict, dict]:
    """Run exact-clock D1-D6 nomination with optional max_gap_s gating and explicit None unknowns."""
    if not frames:
        return {}, {d: [] for d in ALL_DIMENSIONS}, {"scope": {}, "operations": {}}
    cfg = engine.RULES["local"]
    keys = [engine.frame_key(source_meta, f) for f in frames]
    at = {id(f["gray"]): f["t"] for f in frames}
    attempts = defaultdict(int)
    prior_register = engine.register

    def gated_register(left, right, *args):
        attempts["neighborhood_requested"] += 1
        if abs(at[id(left)] - at[id(right)]) > maximum_gap:
            attempts["neighborhood_gap_skipped"] += 1
            return None
        attempts["neighborhood_computed"] += 1
        return prior_register(left, right, *args)

    with patch.object(engine, "register", gated_register):
        foreground = engine.foreground(frames, keys, cfg | {"maximum_regions_per_frame": frames[0]["gray"].size})
    limited = [row | {"candidates": row["candidates"][: cfg["maximum_regions_per_frame"]]} for row in foreground]
    params = Parameters()
    motion = {
        i: pair_metrics(a["gray"], b["gray"], params)
        for i, (a, b) in enumerate(zip(frames, frames[1:]), 1)
        if b["t"] - a["t"] <= maximum_gap
    }
    with patch.object(engine, "foreground", lambda *_: limited), patch.object(engine, "charts", lambda _: motion):
        standard, _, _ = engine.nominate(frames, source_meta, disabled=tuple(disabled_dimensions))

    possible = defaultdict(list)
    engine.object_observations(possible, frames, keys, foreground, cfg)
    disabled_set = set(disabled_dimensions)
    references = dict(standard)
    for d in ("D1", "D3"):
        if d not in disabled_set:
            references[d] = [n | {"frame_id": keys[n["sample"]]} for n in possible[d]]

    positive = {d: defaultdict(list) for d in ALL_DIMENSIONS}
    for d, rows in references.items():
        if d in disabled_set:
            continue
        for row in rows:
            positive[d][row["sample"]].append(row)

    spatial = {i: row for i, row in enumerate(foreground)}
    config_hash = sha256(
        json.dumps([keys, str(maximum_gap), sorted(disabled_set)], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    scope = {
        "context_id": config_hash,
        "pts": [frames[0]["pts"], frames[-1]["pts"]],
        "time_base": frames[0]["time_base"],
        "neighbors": cfg["neighbor_offset"],
        "maximum_gap_seconds": maximum_gap if np.isfinite(maximum_gap) else None,
        "disabled_dimensions": sorted(disabled_set),
    }

    pts_rows: dict[int, dict] = {}
    for i, f in enumerate(frames):
        incoming = motion.get(i)
        pair_candidates = (i, i + 1)
        retained_pairs = [
            j for j in pair_candidates if j in motion and min(frames[j - 1]["sharpness"], frames[j]["sharpness"]) >= 8
        ]
        valid_pairs = [
            j
            for j in retained_pairs
            if motion[j]["registration_valid"] and hypot(motion[j]["dx"], motion[j]["dy"]) <= cfg["max_registration_px"]
        ]
        good_neighborhood = spatial[i]["state"] not in ("quality_abstention", "registration_abstention")
        applicability = {
            "D1": good_neighborhood,
            "D3": good_neighborhood,
            "D2": bool(valid_pairs),
            "D4": i in retained_pairs and bool(incoming and incoming["registration_valid"]),
            "D5": good_neighborhood or bool(retained_pairs),
            "D6": True,
        }
        roots = lambda j: f"{keys[j - 1]}|{keys[j]}:phase_motion"
        neighborhoods = [spatial[i]["root"]] if spatial[i].get("root") else []
        deps = [x["frame_id"] for x in spatial[i]["comparisons"]]
        cells = {}
        for d in ALL_DIMENSIONS:
            if d in disabled_set:
                cells[d] = {
                    "value": None,
                    "state": "disabled",
                    "roots": [],
                    "compare_pts": [],
                    "boxes": [],
                    "roles": [],
                    "strength": None,
                }
                continue
            values = positive[d][i]
            support = sorted({p for row in values for p in row["evidence_root_ids"]})
            candidates = (
                neighborhoods
                if d in ("D1", "D3")
                else [roots(j) for j in retained_pairs]
                if d in ("D2", "D5")
                else [roots(i)]
                if d == "D4" and i in retained_pairs
                else [keys[i]]
                if d == "D6"
                else []
            )
            if d == "D5":
                candidates = [*candidates, *neighborhoods]
            basis = sorted({_pt(p) for row in values for p in row["comparison_frame_ids"]})
            if d in ("D1", "D3", "D5"):
                basis.extend(_pt(v) for v in deps)
            if d in ("D2", "D4", "D5"):
                eligible = [j for j in retained_pairs if d != "D4" or j == i]
                basis.extend(frames[k]["pts"] for j in eligible for k in (j - 1, j))
            boxes = [row["applicable_region"] for row in values if row.get("applicable_region") is not None]
            cells[d] = {
                "value": True if values else False if applicability[d] else None,
                "roots": support or candidates,
                "compare_pts": sorted(set(basis)),
                "boxes": boxes,
                "roles": sorted({row["role"] for row in values}),
                "strength": max((row["priority_within_dimension"] for row in values), default=None),
            }
        pts_rows[int(f["pts"])] = {
            "clock": [int(f["source_frame"]), float(f["t"])],
            "scope": config_hash,
            "properties": cells,
            "neighborhood_state": spatial[i]["state"],
            "incoming_gap_seconds": f["t"] - frames[i - 1]["t"] if i else None,
        }
    attempts["pair_computed"] = len(motion)
    attempts["pair_gap_skipped"] = len(frames) - 1 - len(motion)
    attempts["analysis_frames"] = len(frames)
    return pts_rows, standard, {"scope": scope, "operations": dict(attempts)}


def resample_with_context(
    video_path: str | Path,
    *,
    runtime_root: str | Path | None = None,
    context_pts: list[int] | tuple[int, ...] | None = None,
    bounds_pts: tuple[int, int] | None = None,
    source_dimension: str | None = None,
    target_dimension: str = "D3",
    max_gap_s: float | None = None,
    previous_result: dict | None = None,
) -> dict:
    """Re-measure or cross-dimension resample B on the result/scope of A, keeping originals and fallback."""
    if target_dimension not in ALL_DIMENSIONS:
        raise ValueError(f"Unknown target_dimension {target_dimension!r}")
    if source_dimension is not None and source_dimension not in ALL_DIMENSIONS:
        raise ValueError(f"Unknown source_dimension {source_dimension!r}")

    rt = resolve_visureach_runtime(runtime_root)
    _attach_runtime_paths(rt)
    from if16_research import nominate as engine

    params = Parameters()
    gap_limit = params.max_gap_s if max_gap_s is None else float(max_gap_s)
    video = Path(video_path).resolve()
    stream, clock = probe_source(video)
    size = (320, max(8, round(320 * stream["height"] / stream["width"])))
    rasters = list(raster_stream(video, size, len(clock)))
    frames = []
    for row, bgr in zip(clock, rasters, strict=True):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        frames.append(
            {
                "sample": row["frame"],
                "source_frame": row["frame"],
                "pts": row["pts"],
                "t": row["seconds"],
                "time_base": stream["time_base"],
                "rgb": bgr,
                "gray": gray,
            }
            | quality(gray)
        )
    source_meta = {"sha256": stream["sha256"], "time_base": stream["time_base"], "path": str(video)}

    selected_frames = list(frames)
    if bounds_pts is not None:
        lo, hi = int(bounds_pts[0]), int(bounds_pts[1])
        selected_frames = [f for f in selected_frames if lo <= f["pts"] <= hi]
    if context_pts is not None:
        keep_set = {int(p) for p in context_pts}
        selected_frames = [f for f in selected_frames if f["pts"] in keep_set]

    if not selected_frames:
        return {
            "source_sha256": stream["sha256"],
            "time_base": stream["time_base"],
            "source_dimension": source_dimension,
            "target_dimension": target_dimension,
            "selected_pts": [],
            "points": {},
            "schedules": [],
            "positive_pts": [],
            "unknown_pts": [],
            "fallback_available": previous_result is not None,
            "previous_result_preserved": previous_result,
        }

    # First evaluate source_dimension on full clock if cross-dimension conditioning requested without explicit context_pts.
    full_native = None
    if source_dimension is not None and context_pts is None:
        full_native = {}
        for rows in _by_window(selected_frames).values():
            snap, _, _ = perform_exact_clock(engine, source_meta, rows, float("inf"))
            full_native.update(snap)
        conditioned_pts = [
            f["pts"] for f in selected_frames if full_native[f["pts"]]["properties"][source_dimension]["value"] is True
        ]
        selected_frames = [f for f in selected_frames if f["pts"] in set(conditioned_pts)]

    points: dict[int, dict] = {}
    schedules: list[dict] = []
    for rows in _by_window(selected_frames).values():
        snap, _, detail = perform_exact_clock(engine, source_meta, rows, gap_limit)
        points.update(snap)
        schedules.append(detail)

    positive_pts = sorted(p for p, row in points.items() if row["properties"][target_dimension]["value"] is True)
    unknown_pts = sorted(p for p, row in points.items() if row["properties"][target_dimension]["value"] is None)
    return {
        "source_sha256": stream["sha256"],
        "time_base": stream["time_base"],
        "source_dimension": source_dimension,
        "target_dimension": target_dimension,
        "maximum_gap_seconds": gap_limit if np.isfinite(gap_limit) else None,
        "selected_pts": [int(f["pts"]) for f in selected_frames],
        "points": points,
        "schedules": schedules,
        "positive_pts": positive_pts,
        "unknown_pts": unknown_pts,
        "fallback_available": previous_result is not None,
        "previous_result_preserved": previous_result,
        "prior_full_clock_snapshot": full_native,
    }
