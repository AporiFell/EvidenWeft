"""Cross-dimension resampling, sparse sequence recomputation, and context-bound A -> B measurement."""

from collections import defaultdict
from hashlib import sha256
import json
from itertools import groupby
from math import hypot, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
import gzip
from unittest.mock import patch

import cv2
import numpy as np

from p1.core import Parameters, pair_metrics, quality
from .clock import digest, probe_source, raster_stream
from .indexing import ALL_DIMENSIONS, _attach_runtime_paths, resolve_visureach_runtime
from .weights import compose_three_valued, compute_attribute_weight


def _pt(frame_id: str) -> int:
    return int(frame_id.split(":")[2])


def perform_exact_clock(
    engine,
    source_meta: dict,
    frames: list[dict],
    maximum_gap: float,
    *,
    disabled_dimensions: tuple[str, ...] | list[str] = (),
    measure_dimensions=None,
) -> tuple[dict[int, dict], dict, dict]:
    """Run exact-clock D1-D6 nomination with optional max_gap_s gating and explicit None unknowns."""
    if not frames:
        return {}, {d: [] for d in ALL_DIMENSIONS}, {"scope": {}, "operations": {}}
    cfg = engine.RULES["local"]
    requested = set(ALL_DIMENSIONS if measure_dimensions is None else measure_dimensions)
    need_foreground = bool(requested & {"D1", "D3", "D5"})
    need_motion = bool(requested & {"D2", "D4", "D5"})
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
        foreground = (engine.foreground(frames, keys, cfg | {"maximum_regions_per_frame": frames[0]["gray"].size})
                      if need_foreground else [{"state": "uncomputed", "candidates": [], "comparisons": []} for _ in frames])
    limited = [row | {"candidates": row["candidates"][: cfg["maximum_regions_per_frame"]]} for row in foreground]
    params = Parameters()
    motion = {
        i: pair_metrics(a["gray"], b["gray"], params)
        for i, (a, b) in enumerate(zip(frames, frames[1:]), 1)
        if need_motion and b["t"] - a["t"] <= maximum_gap
    }
    with patch.object(engine, "foreground", lambda *_: limited), patch.object(engine, "charts", lambda _: motion):
        options = {"requested": requested} if measure_dimensions is not None else {}
        standard, _, _ = engine.nominate(frames, source_meta, disabled=tuple(disabled_dimensions), **options)

    possible = defaultdict(list)
    if need_foreground:
        engine.object_observations(possible, frames, keys, foreground, cfg)
    disabled_set = set(disabled_dimensions)
    references = dict(standard)
    for d in ("D1", "D3"):
        if d in requested and d not in disabled_set:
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
            if d in disabled_set or d not in requested:
                cells[d] = {
                    "value": None,
                    "state": "disabled" if d in disabled_set else "uncomputed",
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
    attempts["pair_gap_skipped"] = len(frames) - 1 - len(motion) if need_motion else 0
    attempts["analysis_frames"] = len(frames)
    return pts_rows, standard, {"scope": scope, "operations": dict(attempts)}


def _engine(runtime_root):
    runtime = resolve_visureach_runtime(runtime_root)
    _attach_runtime_paths(runtime)
    from if16_research import nominate
    cv2.setNumThreads(1)
    return nominate


def _measure(video, stream, rows, engine, maximum_gap, disabled, *, sparse=False, decoded=None, dimensions=None):
    size = (320, max(8, round(320 * stream["height"] / stream["width"])))
    ordinals = [r["frame"] for r in rows] if sparse else None
    if decoded is None:
        decoded = raster_stream(video, size, len(rows), ordinals=ordinals) if rows else ()
    source = {"sha256": stream["sha256"], "time_base": stream["time_base"], "path": str(video)}
    points, nominations, schedules = {}, defaultdict(set), []
    for _, window in groupby(zip(rows, decoded, strict=True), lambda pair: int(pair[0]["seconds"] // 30)):
        frames = []
        for row, bgr in window:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            frames.append({
                "sample": row["frame"], "source_frame": row["frame"], "pts": row["pts"],
                "t": row["seconds"], "time_base": stream["time_base"], "gray": gray, "rgb": bgr,
            } | quality(gray))
        snapshot, standard, schedule = perform_exact_clock(
            engine, source, frames, maximum_gap, disabled_dimensions=disabled, measure_dimensions=dimensions)
        points.update(snapshot)
        for d, proposals in standard.items():
            nominations[d].update(_pt(row["frame_id"]) for row in proposals)
        schedules.append(schedule)
    return points, {d: sorted(nominations[d]) for d in ALL_DIMENSIONS}, schedules


def native_inventory(video_path, *, runtime_root=None, disabled_dimensions=(), cache_dir=None, version="",
                     expected_sha=None):
    """Measure the CR-06 B predicate, optionally persisting source/version-bound results."""
    disabled = tuple(sorted(set(disabled_dimensions)))
    if set(disabled) - set(ALL_DIMENSIONS):
        raise ValueError("Invalid disabled dimension")
    video = Path(video_path).resolve()
    # A host-verified index signature avoids a repeated frame probe on cache hits.
    source_sha = expected_sha or digest(video)
    cache = None
    if cache_dir is not None and version:
        binding = sha256(json.dumps([source_sha, version, disabled]).encode()).hexdigest()
        cache = Path(cache_dir) / f"ic01-native-{binding}.json.gz"
        if cache.is_file():
            with gzip.open(cache, "rt", encoding="utf-8") as handle:
                result = json.load(handle)
            if result["stream"]["sha256"] != source_sha or result["version"] != version:
                raise ValueError("Native measurement cache binding mismatch")
            result["points"] = {int(p): v for p, v in result["points"].items()}
            return result, True

    stream, clock = probe_source(video)
    if stream["sha256"] != source_sha:
        raise ValueError("Source changed during native measurement")
    points, nominations, schedules = _measure(video, stream, clock, _engine(runtime_root), float("inf"), disabled)
    result = {"stream": stream, "clock": clock, "points": points, "nominations": nominations,
              "schedules": schedules, "version": version, "disabled_dimensions": disabled}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache.parent, delete=False) as handle:
            pending = Path(handle.name)
        try:
            with gzip.open(pending, "wt", encoding="utf-8") as handle:
                json.dump(result, handle, separators=(",", ":"))
            pending.replace(cache)
        finally:
            pending.unlink(missing_ok=True)
    return result, False


def demand_inventory(video, source_binding, *, runtime_root, cache_dir, bounds_pts=None,
                     dimensions=(), disabled_dimensions=(), cache_only=False):
    """Original-context CR-06 measurements using complete real clock windows."""
    from .demand import read_rasters, select_bounds, support_windows, write_json

    stream, clock = source_binding
    bounds = select_bounds(clock, bounds_pts)
    windows = support_windows(clock, bounds)
    dimensions = sorted(set(dimensions))
    storage = Path(cache_dir)
    points = {row["pts"]: {} for row in clock}
    nominations = {d: [] for d in ALL_DIMENSIONS}
    schedules, computed, missing = [], [], []
    decoded_count = 0
    size = (320, max(8, round(320 * stream["height"] / stream["width"])))
    engine = _engine(runtime_root) if dimensions else None
    for window, window_rows in groupby(clock, lambda r: int(r["seconds"] // 30)):
        if window not in windows or not dimensions:
            continue
        rows = list(window_rows)
        path = storage / "native" / f"{window}-{'-'.join(dimensions)}.json.gz"
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as reader:
                snapshot, nominations_here, scopes = json.load(reader)
        elif cache_only:
            missing.append(window)
            continue
        else:
            ordinals = [row["frame"] for row in rows]
            rasters, count = read_rasters(
                video, size, ordinals, storage / "rasters", pix_fmt="bgr24",
                fallback_dirs=(storage / "relation" / "raster", storage / "catalogue-pixels"),
            )
            decoded_count += count
            snapshot, nominations_here, scopes = _measure(
                video, stream, rows, engine, float("inf"), disabled_dimensions,
                decoded=(rasters[i] for i in ordinals), dimensions=dimensions,
            )
            computed.append(window)
            write_json(path, [snapshot, nominations_here, scopes])
        points.update({int(pts): value for pts, value in snapshot.items()})
        for d in dimensions:
            nominations[d].extend(nominations_here[d])
        schedules.extend(scopes)
    return {"stream": stream, "clock": clock, "points": points, "nominations": nominations,
            "schedules": schedules}, {"windows_computed": computed, "windows_uncomputed": missing,
                                       "raster_emitted_by_decoder": decoded_count}



def attribute_cells(inventory, carriers, attributes, *, bounds_pts=None, roi=None, include_evidence=False):
    """Use actual carriers and strong Kleene predicates with original temporal context."""
    points = inventory["points"]
    bounds = _bounds(bounds_pts, points)
    analysis_roi = _analysis_roi(inventory["stream"], roi)
    return {
        carrier: {attr: _attribute_cell(inventory, [p for p in sorted(set(ids)) if bounds[0] <= p <= bounds[1]],
                                       attr, bounds, roi, analysis_roi, include_evidence)
                  for attr in attributes}
        for carrier, ids in carriers.items()
    }


def _attribute_cell(inventory, pts, attribute, bounds, roi, analysis_roi, include_evidence):
    points = inventory["points"]
    pieces = attribute.split("_")
    if len(pieces) == 1 and attribute in ALL_DIMENSIONS:
        terms, op = (attribute,), None
    elif len(pieces) == 3 and pieces[0] in ALL_DIMENSIONS and pieces[2] in ALL_DIMENSIONS and pieces[1] in ("AND", "OR"):
        terms, op = (pieces[0], pieces[2]), pieces[1].lower()
    else:
        raise ValueError(f"Unknown native attribute predicate {attribute!r}")
    def values_at(p):
        return [points[p]["properties"][t] for t in terms]

    def state(term, cell):
        if analysis_roi is None:
            return cell["value"]
        return _regional_state(cell, analysis_roi) if term != "D6" else None

    values = {}
    for p in pts:
        observations = [state(term, cell) for term, cell in zip(terms, values_at(p), strict=True)]
        values[p] = observations[0] if op is None else compose_three_valued(*observations, op)
    stream = inventory["stream"]
    scope = {"source_sha256": stream["sha256"], "time_base": stream["time_base"],
             "pts_bounds": list(bounds), "native_xywh": roi,
             "coordinate_space": "320-wide analysis raster", "original_context_ids": sorted({points[p]["scope"] for p in pts})}
    weight = compute_attribute_weight(pts, values, scope=scope, source="original_context_predicate")
    detail = {}
    if include_evidence:
        detail = {**weight, "predicate": attribute, "unit": "unique_source_pts",
                  "passed_pts": [p for p,v in values.items() if v is True],
                  "failed_pts": [p for p,v in values.items() if v is False],
                  "unknown_pts": [p for p,v in values.items() if v is None],
                  "calculation_roots": sorted({root for p in pts for cell in values_at(p) for root in cell["roots"]}),
                  "support_by_pts": {p: [{"compare_pts": cell["compare_pts"], "boxes": cell["boxes"],
                                         "roots": cell["roots"]} for cell in values_at(p)] for p in pts}}
    return weight, detail


def _bounds(bounds, points):
    if bounds is None:
        return min(points), max(points)
    if len(bounds) != 2 or any(type(p) is not int or p not in points for p in bounds) or bounds[0] > bounds[1]:
        raise ValueError("Use ordered, actual source PTS as interval bounds")
    return tuple(bounds)


def _analysis_roi(stream, roi):
    if roi is None:
        return None
    if len(roi) != 4 or any(type(v) is not int for v in roi):
        raise ValueError("ROI must be four integer source pixels")
    x, y, w, h = roi
    width, height = stream["width"], stream["height"]
    if min(x,y) < 0 or min(w,h) <= 0 or x+w > width or y+h > height:
        raise ValueError("ROI falls outside source pixels")
    scale = 320 / width, max(8, round(320 * height / width)) / height
    return [v * scale[i%2] for i,v in enumerate(roi)]


def _regional_state(cell, roi):
    if cell["value"] is not True:
        return cell["value"]
    if not cell["boxes"]:
        return None
    x, y, w, h = roi
    return any(x < a+c and a < x+w and y < b+d and b < y+h for a,b,c,d in cell["boxes"])


def resample_with_context(
    video_path: str | Path, *, runtime_root=None, context_pts=None, bounds_pts=None,
    source_dimension=None, target_dimension="D3", max_gap_s=None, previous_result=None,
    mode="C", roi=None, inventory=None, nominations=None, disabled_dimensions=(),
    demand_cache_dir=None,
) -> dict:
    """A intersects emitted nominations, B keeps native context, C rebuilds sparse context, D searches the native range."""
    if target_dimension not in ALL_DIMENSIONS or source_dimension not in (*ALL_DIMENSIONS, None):
        raise ValueError("Unknown source or target dimension")
    if mode not in "ABCD" or len(mode) != 1:
        raise ValueError("Select exactly one resampling mode A, B, C, or D")
    if max_gap_s is not None and (mode != "C" or not isfinite(max_gap_s) or max_gap_s <= 0):
        raise ValueError("Only sparse mode C takes a positive finite max_gap_s")
    if roi is not None and mode != "D":
        raise ValueError("Only range mode D takes a spatial ROI")
    video = Path(video_path).resolve()
    if inventory is None:
        inventory, _ = native_inventory(video, runtime_root=runtime_root, disabled_dimensions=disabled_dimensions)
    points = inventory["points"]
    stream = inventory["stream"]
    published = inventory["nominations"] if nominations is None else nominations
    input_bounds = _bounds(bounds_pts, points)
    if previous_result is not None:
        if previous_result.get("source_sha256") != stream["sha256"] or previous_result.get("time_base") != stream["time_base"]:
            raise ValueError("Previous result belongs to another source or source clock")
        prev_lo, prev_hi = _bounds(previous_result["bounds_pts"], points)
        if bounds_pts is None:
            input_bounds = (prev_lo, prev_hi)
        elif input_bounds[0] < prev_lo or input_bounds[1] > prev_hi:
            raise ValueError("New bounds exceed the previous result scope")
        parent_pts = set(previous_result["positive_pts"])
    else:
        parent_pts = set(points)

    if context_pts is not None:
        if any(type(p) is not int or p not in points for p in context_pts):
            raise ValueError("context_pts must be actual source PTS")
        if previous_result is not None and not set(context_pts) <= parent_pts:
            raise ValueError("Explicit context must be within the previous qualifying set")
        parent_pts &= set(context_pts)
    source = set(published[source_dimension]) if source_dimension else set(points)
    lo, hi = input_bounds
    carrier = sorted(p for p in source & parent_pts if lo <= p <= hi)
    selected = carrier
    scope_roi = previous_result.get("roi") if previous_result is not None else None
    schedules = []
    gap = None
    if mode == "C":
        gap = Parameters().max_gap_s if max_gap_s is None else max_gap_s
        retained = set(carrier)
        clock = [row for row in inventory["clock"] if row["pts"] in retained]
        decoded = None
        if demand_cache_dir is not None:
            from .demand import read_rasters
            ordinals = [row["frame"] for row in clock]
            size = (320, max(8, round(320 * stream["height"] / stream["width"])))
            pixels, _ = read_rasters(video, size, ordinals, Path(demand_cache_dir) / "relation" / "raster")
            decoded = (pixels[i] for i in ordinals)
        measured, _, schedules = _measure(video, stream, clock, _engine(runtime_root), gap, disabled_dimensions,
                                          sparse=True, decoded=decoded,
                                          dimensions=[target_dimension] if demand_cache_dir is not None else None)
    else:
        if mode == "D":
            if bounds_pts is None and previous_result is None:
                raise ValueError("Range mode D needs explicit time bounds or a previous scope")
            if roi is None and previous_result is not None:
                roi = previous_result.get("roi")
            if previous_result is not None and (parent_roi := previous_result.get("roi")):
                if not roi or len(roi) != 4:
                    raise ValueError("Use an ROI within the previous result")
                x, y, w, h = roi
                a, b, c, d = parent_roi
                if x < a or y < b or x+w > a+c or y+h > b+d:
                    raise ValueError("New ROI exceeds the previous result scope")
            selected = [p for p in points if lo <= p <= hi]
            scope_roi = roi
        measured = {p: points[p] for p in selected}
        if mode == "A":
            measured = {p: {} for p in selected}
        else:
            scope_ids = {row["scope"] for row in measured.values()}
            schedules = [detail["scope"] for detail in inventory["schedules"]
                         if detail["scope"]["context_id"] in scope_ids]

    nominations_for_target = set(published[target_dimension])
    disabled = target_dimension in disabled_dimensions
    analysis_roi = _analysis_roi(stream, roi)
    values = {}
    for p,row in measured.items():
        if mode == "A":
            value = None if disabled else p in nominations_for_target
        elif analysis_roi is not None:
            value = _regional_state(row["properties"][target_dimension], analysis_roi) if target_dimension != "D6" else None
        else:
            value = row["properties"][target_dimension]["value"]
        values[p] = value

    positive = [p for p,v in values.items() if v is True]
    unknown = [p for p,v in values.items() if v is None]
    failed = [p for p,v in values.items() if v is False]
    carrier_set = set(carrier)
    return {"source_sha256": stream["sha256"], "time_base": stream["time_base"], "mode": mode,
            "source_dimension": source_dimension, "target_dimension": target_dimension,
            "maximum_gap_seconds": gap, "bounds_pts": list(input_bounds), "roi": scope_roi,
            "carrier_pts": carrier, "selected_pts": selected, "points": measured, "schedules": schedules,
            "positive_pts": sorted(positive), "unknown_pts": sorted(unknown), "failed_pts": sorted(failed),
            "retained_pts": sorted(carrier_set.intersection(positive)), "new_pts": sorted(set(positive)-carrier_set),
            "carrier_weight": compute_attribute_weight(carrier, {p: values[p] for p in carrier}),
            "new_measurements": mode == "C" and bool(carrier),
            "fallback_available": previous_result is not None}
