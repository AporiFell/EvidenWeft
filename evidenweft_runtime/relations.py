"""Local measurements (R0, R1, R3, R4), discrete relation evolution (E), and Figure 1/2 route links."""

import base64
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import combinations
import json
from math import atan2, degrees
from pathlib import Path
import sys
from uuid import uuid4
import zlib

import cv2
import numpy as np

from p1.core import Parameters, pair_metrics
from .clock import comparison_plan, digest, frame_id, probe_source, raster_stream
from .demand import coverage, read_rasters, roi_to_analysis, select_bounds, support_windows, write_bytes_atomic, write_json
from .indexing import _attach_runtime_paths, resolve_visureach_runtime
from .spatial import SpatialStudy, paired_endpoints

COORDINATE_SCOPE = "unrotated 320-wide analysis pixels; native pixel center = (grid+.5)*native/grid-.5"
RELATION_OPTIONS = ("R0", "R3", "R4", "E", "spatial")
CHANGE_STATES = {"approaching", "separating", "direction_changed"}
ARM_GROUP_MODE = {"R1": "spatial", "R3": "coherent", "R4": "coherent"}
_BUNDLE_FLUSH_BATCH = 128


def _encode_tracks(a: np.ndarray, b: np.ndarray, error: np.ndarray, methods: np.ndarray) -> list[list]:
    out = []
    for arr in (a, b, error, methods):
        c = np.ascontiguousarray(arr)
        out.append([str(c.dtype), list(c.shape), base64.b64encode(c.tobytes()).decode("ascii")])
    return out


def _decode_tracks(saved: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shapes = ((-1, 2), (-1, 2), (-1,), (-1,))
    decoded = []
    for item, fallback_shape in zip(saved, shapes, strict=True):
        if len(item) == 3 and isinstance(item[2], str):
            dtype, shape, b64 = item
            arr = np.frombuffer(base64.b64decode(b64), dtype=np.dtype(dtype)).reshape(shape).copy()
            decoded.append(arr)
        else:
            dtype, value = item
            decoded.append(np.asarray(value, dtype=dtype).reshape(fallback_shape))
    return tuple(decoded)


class _WindowRelationStore:
    """Crash-safe batched window persistence for tracks, groups, and R0/R1/R3/R4 results."""

    def __init__(self, root_cache: Path | None, reads: Counter):
        self.root_cache = Path(root_cache) if root_cache is not None else None
        self.windows_dir = (self.root_cache / "windows") if self.root_cache is not None else None
        self.reads = reads
        self._windows: dict[int, dict[str, dict]] = {}
        self._seq: dict[int, int] = {}
        self._seg_counts: dict[int, int] = {}

    def _bundle_path(self, win: int) -> Path:
        return self.windows_dir / f"win-{win}.bundle.zlib"

    def _seg_paths(self, win: int) -> list[Path]:
        if self.windows_dir is None or not self.windows_dir.is_dir():
            return []
        return sorted(self.windows_dir.glob(f"win-{win}-seg-*.zlib"))

    def _load_zlib_doc(self, path: Path) -> dict | None:
        try:
            raw = path.read_bytes()
            doc = json.loads(zlib.decompress(raw).decode("utf-8"))
            if not isinstance(doc, dict):
                raise ValueError("Window bundle must decode to dict")
            return doc
        except (OSError, zlib.error, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self.reads["corrupt_cache_segments_discarded"] += 1
            path.unlink(missing_ok=True)
            return None

    def get_window(self, win: int) -> dict[str, dict]:
        if win in self._windows:
            return self._windows[win]
        store: dict[str, dict] = {}
        segs = []
        if self.windows_dir is not None:
            for stale in self.windows_dir.glob(f".win-{win}*.pending*"):
                stale.unlink(missing_ok=True)
            bundle = self._bundle_path(win)
            if bundle.is_file():
                doc = self._load_zlib_doc(bundle)
                if doc is not None:
                    for k, v in doc.items():
                        if isinstance(v, dict):
                            store[k] = v
            segs = self._seg_paths(win)
            for seg in segs:
                doc = self._load_zlib_doc(seg)
                if doc is not None:
                    for k, v in doc.items():
                        if isinstance(v, dict):
                            store.setdefault(k, {}).update(v)
        self._windows[win] = store
        self._seq[win] = len(segs)
        self._seg_counts[win] = len(segs)
        return store

    def flush_dirty(self, win: int, dirty: dict[str, dict]) -> None:
        if not dirty or self.windows_dir is None:
            return
        self.windows_dir.mkdir(parents=True, exist_ok=True)
        store = self.get_window(win)
        for k, v in dirty.items():
            store.setdefault(k, {}).update(v)
        seq = self._seq.get(win, 0)
        self._seq[win] = seq + 1
        seg_path = self.windows_dir / f"win-{win}-seg-{seq:04d}-{uuid4().hex[:8]}.zlib"
        payload = zlib.compress(json.dumps(dirty, separators=(",", ":"), allow_nan=False).encode("utf-8"), level=1)
        write_bytes_atomic(seg_path, payload)
        self._seg_counts[win] = self._seg_counts.get(win, 0) + 1
        self.reads["cache_segments_flushed"] += 1
        dirty.clear()

    def compact_all(self) -> None:
        if self.windows_dir is None:
            return
        for win, store in self._windows.items():
            if not store or self._seg_counts.get(win, 0) <= 0:
                continue
            segs = self._seg_paths(win)
            if not segs:
                continue
            payload = zlib.compress(json.dumps(store, separators=(",", ":"), allow_nan=False).encode("utf-8"), level=1)
            write_bytes_atomic(self._bundle_path(win), payload)
            for seg in segs:
                seg.unlink(missing_ok=True)
            self._seg_counts[win] = 0
            self.reads["cache_bundles_compacted"] += 1


def _dump_json(path: Path, value: object) -> None:
    write_bytes_atomic(path, json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def _dump_gzip(path: Path, value: object) -> None:
    write_json(path, value)


def fit_point_support(gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[str, list[dict]]:
    """CR-01 R0: measure near-span two-point distance change after static median translation subtraction."""
    corners = cv2.goodFeaturesToTrack(gray_a, 240, 0.012, 4)
    if corners is None or len(corners) < 8:
        return "insufficient_texture", []
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, corners, None, winSize=(15, 15), maxLevel=2)
    restored, back, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, moved, None, winSize=(15, 15), maxLevel=2)
    accept = (ok[:, 0] == 1) & (back[:, 0] == 1) & (np.linalg.norm(restored[:, 0] - corners[:, 0], axis=1) < 0.75)
    start, end = corners[accept, 0], moved[accept, 0]
    if len(start) < 8:
        return "correspondence_abstention", []
    translation = np.median(end - start, axis=0)
    residual = np.linalg.norm(end - start - translation, axis=1)
    static = np.flatnonzero(residual < 1.0)
    motion = np.flatnonzero(residual >= 2.5)
    if len(static) < max(6, len(start) // 2):
        return "translation_scope_unsupported", []
    findings: list[dict] = []
    for i in motion[np.argsort(-residual[motion])]:
        if any(np.linalg.norm(start[i] - np.asarray(row["before"][0])) < 12 for row in findings):
            continue
        now = np.linalg.norm(start[i] - start[static], axis=1)
        then = np.linalg.norm(end[i] - end[static], axis=1)
        diff = then - now
        local = np.flatnonzero((now >= 8) & (now <= 52) & (np.abs(diff) >= 2.5))
        if not len(local):
            continue
        j = local[np.argmin(now[local])]
        peer = static[j]
        findings.append(
            {
                "before": [start[i].tolist(), start[peer].tolist()],
                "after": [end[i].tolist(), end[peer].tolist()],
                "before_distance_px": float(now[j]),
                "after_distance_px": float(then[j]),
                "distance_delta_px": float(diff[j]),
                "change": "separation" if diff[j] > 0 else "approach",
                "global_translation_xy": translation.tolist(),
                "retained_matches": int(len(start)),
                "translation_support": int(len(static)),
                "physical_relation": None,
                "domain": "two tracked image points",
            }
        )
        if len(findings) == 8:
            break
    return ("measured" if findings else "no_scoped_distance_change"), findings


def _descriptor_frame(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    sift = cv2.SIFT_create(nfeatures=420)
    keys, desc = sift.detectAndCompute(gray, None)
    pts = np.asarray([k.pt for k in keys], np.float32).reshape(-1, 2)
    return pts, desc


def source_tracks(grays: list[np.ndarray], i: int, j: int, cache: dict, mutual_fn, elapsed: float):
    """Track GFTT+LK correspondences and fall back to mutual SIFT descriptors on longer spans."""
    a, b = grays[i], grays[j]
    if ("gftt", i) not in cache:
        cache["gftt", i] = cv2.goodFeaturesToTrack(a, 300, 0.012, 4)
    corners = cache["gftt", i]
    start, end, err = np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    flow_count = 0
    if corners is not None and len(corners) >= 3:
        moved, ok, score = cv2.calcOpticalFlowPyrLK(a, b, corners, None, winSize=(15, 15), maxLevel=2)
        rev, back, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, winSize=(15, 15), maxLevel=2)
        error = np.linalg.norm(rev[:, 0] - corners[:, 0], axis=1)
        height, width = a.shape
        valid = (ok[:, 0] == 1) & (back[:, 0] == 1) & (error < 0.70) & (score[:, 0] < 27) & np.isfinite(moved[:, 0]).all(axis=1)
        valid &= np.all((moved[:, 0] >= 2) & (moved[:, 0] < np.array([width - 2, height - 2])), axis=1)
        start, end, err = corners[valid, 0], moved[valid, 0], error[valid]
        flow_count = int(valid.sum())

    descriptor_count = 0
    if elapsed >= 0.30 or flow_count < 32:
        for k in (i, j):
            if ("sift", k) not in cache:
                cache["sift", k] = _descriptor_frame(grays[k])
        sa, da = cache["sift", i]
        sb, db = cache["sift", j]
        matches = mutual_fn(da, db)
        if matches:
            x, y = np.asarray(matches).T
            aa, bb = sa[x], sb[y]
            if len(start):
                keep = np.linalg.norm(aa[:, None] - start[None, :], axis=2).min(axis=1) >= 4
                keep &= np.linalg.norm(bb[:, None] - end[None, :], axis=2).min(axis=1) >= 4
                aa, bb = aa[keep], bb[keep]
            descriptor_count = len(aa)
            start = np.vstack((start, aa))
            end = np.vstack((end, bb))
            err = np.r_[err, np.full(len(aa), 0.80)]
    methods = np.r_[np.zeros(flow_count, np.uint8), np.ones(descriptor_count, np.uint8)]
    return start, end, err, methods, {"lk": flow_count, "mutual_sift": descriptor_count}


def describe_groups(start: np.ndarray, end: np.ndarray, error: np.ndarray, methods: np.ndarray, mode: str) -> list[dict]:
    """Cluster point correspondences into 'spatial' or motion-'coherent' groups."""
    if len(start) < 3:
        return []
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    for n, xy in enumerate(start):
        cells[tuple(map(int, xy // 24))].append(n)
    movement = end - start
    groups: list[dict] = []
    for cell, ids in sorted(cells.items()):
        rest = np.asarray(ids)
        while len(rest) >= 3:
            if mode == "coherent":
                vectors = movement[rest]
                nearby = np.linalg.norm(vectors[:, None] - vectors[None, :], axis=2) <= 1.65
                seed = int(np.argmax(nearby.sum(axis=1)))
                select = nearby[seed]
                chosen = rest[select]
                rest = rest[~select]
            else:
                chosen, rest = rest, []
            if len(chosen) < 3:
                continue
            coords = start[chosen]
            area = cv2.contourArea(cv2.convexHull(coords.astype(np.float32)))
            if area < 5:
                continue
            origin = np.median(start[chosen], axis=0)
            delta = np.median(movement[chosen], axis=0)
            spread = float(np.median(np.linalg.norm(movement[chosen] - delta, axis=1)))
            if spread > 2.5:
                continue
            groups.append(
                {
                    "id": len(groups),
                    "tile": list(cell),
                    "before": origin.tolist(),
                    "after": (origin + delta).tolist(),
                    "delta": delta.tolist(),
                    "points": chosen.tolist(),
                    "spread_px": spread,
                    "track_uncertainty_px": float(np.median(error[chosen])),
                    "hull_area_px2": float(area),
                    "descriptor_points": int(methods[chosen].sum()),
                    "scope": "sampled native image structure",
                }
            )
    return groups


def _inside_hull(points, hull) -> bool:
    return hull is not None and all(cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0 for x, y in points)


def _transform(points, m):
    a = np.asarray(m)
    return np.asarray(points) @ a[:, :2].T + a[:, 2]


def reference_model(a, b, shape, gray_a, gray_b, phase_fn):
    """Fit global translation/similarity/affine reference models with 4-fold held-out validation."""
    height, width = shape
    if len(a) < 20:
        return {"status": "insufficient_matches"}, None
    order = np.lexsort((a[:, 0], a[:, 1]))
    validation = order[::4]
    training = np.delete(order, np.arange(0, len(order), 4))
    x, y = a[training].astype(np.float32), b[training].astype(np.float32)
    translation = np.c_[np.eye(2), np.median(y - x, axis=0)]
    cv2.setRNGSeed(1602)
    similarity, _ = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC, ransacReprojThreshold=1.4)
    cv2.setRNGSeed(1602)
    affine, _ = cv2.estimateAffine2D(x, y, method=cv2.RANSAC, ransacReprojThreshold=1.4)
    phase_row = phase_fn(gray_a, gray_b)
    options, valid = [], []
    for label, m in (("translation", translation), ("similarity", similarity), ("affine", affine)):
        if m is None or not np.isfinite(m).all() or not 0.45 < np.linalg.det(m[:, :2]) < 2.1:
            continue
        residual = np.linalg.norm(_transform(a, m) - b, axis=1)
        hold = residual[validation]
        tested = validation[hold <= 1.45]
        before = cv2.convexHull(a[tested].astype(np.float32)) if len(tested) > 2 else None
        after = cv2.convexHull(b[tested].astype(np.float32)) if len(tested) > 2 else None
        coverage = cv2.contourArea(before) / (height * width) if before is not None else 0.0
        ratio = float(np.mean(hold <= 1.45))
        tiles = {tuple((p // 45).astype(int)) for p in a[tested]}
        error = float(np.median(hold))
        options.append(
            {
                "name": label,
                "heldout_count": len(validation),
                "inlier_fraction": ratio,
                "area_fraction": coverage,
                "tiles": len(tiles),
                "median_error_px": error,
                "matrix": m.tolist(),
            }
        )
        if ratio >= 0.60 and coverage >= 0.20 and len(tiles) >= 8 and error <= 1.15:
            valid.append((options[-1], before, after))
    out = {
        "status": "unresolved_mixed_or_weak_reference",
        "candidates": options,
        "phase_translation": phase_row,
        "training_count": len(training),
        "validation_count": len(validation),
    }
    if not valid:
        return out, None
    best = max(r["inlier_fraction"] for r, _, _ in valid)
    model, left, right = next((r, l, rgt) for r, l, rgt in valid if r["inlier_fraction"] >= best - 0.06)
    chosen = model | {"before_hull": left[:, 0].tolist(), "after_hull": right[:, 0].tolist()}
    return out | {"status": "heldout_reference", "chosen": chosen}, (left, right)


def local_reference(a, b, g, h, fit_fn):
    """Fit local excluded-group affine reference around a pair of groups."""
    p, q = np.asarray([g["before"], h["before"]])
    pad = 30
    mask = np.all((a >= np.minimum(p, q) - pad) & (a <= np.maximum(p, q) + pad), axis=1)
    mask[g["points"] + h["points"]] = False
    outcome, m = fit_fn(a.astype(np.float32), b.astype(np.float32), mask)
    if m is None:
        return None
    points = np.asarray(outcome["fit_points"] + outcome["held_points"])
    left = cv2.convexHull(points[:, :2].astype(np.float32))
    right = cv2.convexHull(points[:, 2:].astype(np.float32))
    if not (_inside_hull([g["before"], h["before"]], left) and _inside_hull([g["after"], h["after"]], right)):
        return None
    return {
        "name": "local_affine",
        "matrix": m.tolist(),
        "median_error_px": outcome["median_px"],
        "heldout_count": outcome["held_count"],
        "before_hull": left[:, 0].tolist(),
        "after_hull": right[:, 0].tolist(),
    }


def _signed_angle(v, w) -> float:
    return degrees(atan2(v[0] * w[1] - v[1] * w[0], v @ w))


def geometry(before, after, origin, reference=None) -> dict:
    a = np.asarray(before, np.float64)
    b = np.asarray(after, np.float64)
    shift = np.asarray(origin, np.float64)
    a, b = a - shift, b - shift
    vector = a[0] - a[1]
    final = b[0] - b[1]
    move = b - a
    if reference is not None:
        matrix = np.asarray(reference["matrix"])
        back = np.linalg.inv(np.vstack((matrix, [0.0, 0.0, 1.0])))[:2]
        b = _transform(b + shift, back) - shift
    v1 = b[0] - b[1]
    measured = v1 - vector
    d0, d1 = np.linalg.norm(vector), np.linalg.norm(v1)
    return {
        "positions": [a.tolist(), (a + move).tolist()],
        "displacements_xy": move.tolist(),
        "displacement_magnitudes": np.linalg.norm(move, axis=1).tolist(),
        "displacement_directions_deg": [degrees(atan2(y, x)) if abs(x) + abs(y) > 1e-7 else None for x, y in move],
        "relative_vector_before_xy": vector.tolist(),
        "relative_vector_after_xy": v1.tolist(),
        "image_relative_vector_after_xy": final.tolist(),
        "delta_xy": measured.tolist(),
        "distance_before_px": float(d0),
        "distance_after_px": float(d1),
        "distance_delta_px": float(d1 - d0),
        "angle_delta_deg": _signed_angle(vector, v1),
        "relative_change_px": float(np.linalg.norm(measured)),
    }


def motion_label(g: dict, error: float) -> str | None:
    relative = g["relative_change_px"]
    radial = g["distance_delta_px"]
    if relative <= max(1.0, error * 0.85):
        if min(g["displacement_magnitudes"]) >= 2.0:
            return "relative_position_maintained_with_motion"
        return None
    if relative < max(2.25, error * 1.7):
        return None
    if abs(radial) >= max(1.6, relative * 0.50, error * 1.2):
        return "separating" if radial > 0 else "approaching"
    return "direction_changed"


def relation_rows(groups, a, b, reference, hulls, fit_fn) -> list[dict]:
    """Derive R1/R3/R4 group relation observations."""
    candidates = []
    moving = [g["before"] for g in groups if np.linalg.norm(g["delta"]) >= 2.25]
    for u, v in combinations(groups, 2):
        before = np.asarray([u["before"], v["before"]])
        after = np.asarray([u["after"], v["after"]])
        distance = np.linalg.norm(before[0] - before[1])
        if distance < 15 or distance > 112:
            continue
        raw_motion = max(np.linalg.norm(u["delta"]), np.linalg.norm(v["delta"]))
        stationary_context = (
            raw_motion < 1.3
            and bool(moving)
            and np.min(np.linalg.norm(np.asarray(moving) - before.mean(axis=0), axis=1)) < 52
        )
        if raw_motion < 1.65 and not stationary_context:
            continue
        quality = u["spread_px"] + v["spread_px"] + u["track_uncertainty_px"] + v["track_uncertainty_px"]
        score = (min(len(u["points"]), len(v["points"])) ** 0.65) / ((1.0 + quality) * (22.0 + distance) ** 0.55)
        candidates.append((score, u, v, before, after, quality, stationary_context))

    posed: list[dict] = []
    active: dict[int, int] = {}
    stationary_count = 0
    for _, u, v, before, after, quality, stationary_context in sorted(candidates, key=lambda c: -c[0]):
        if stationary_context and stationary_count >= 2:
            continue
        if max(active.get(u["id"], 0), active.get(v["id"], 0)) >= 2:
            continue
        ref = None
        semantics = "image_plane"
        if reference is not None:
            if hulls is not None and _inside_hull(before, hulls[0]) and _inside_hull(after, hulls[1]):
                ref = reference["chosen"]
            elif not posed or len(posed) < 8:
                ref = local_reference(a, b, u, v, fit_fn)
            semantics = "validated_reference_coordinates" if ref is not None else "image_plane_reference_unresolved"
        out = geometry(before, after, (0.0, 0.0), ref)
        kind = motion_label(out, quality + (ref["median_error_px"] if ref else 0.0))
        if kind is None and stationary_context and out["relative_change_px"] <= 1.1:
            kind = "relative_position_maintained_while_neighbor_changes"
        if kind is None:
            continue
        stationary_count += bool(stationary_context)
        if ref and kind == "relative_position_maintained_with_motion":
            residual = np.asarray(out["positions"][1]) - _transform(out["positions"][0], ref["matrix"])
            kind = (
                "relative_position_maintained_on_reference"
                if np.linalg.norm(residual, axis=1).max() < 1.75
                else "relative_position_maintained_off_reference"
            )
        active[u["id"]] = active.get(u["id"], 0) + 1
        active[v["id"]] = active.get(v["id"], 0) + 1
        posed.append(
            {
                "groups": [u["id"], v["id"]],
                "relation": kind,
                "geometry": out,
                "reference": ref["name"] if ref else None,
                "local_reference": ref if ref and ref["name"] == "local_affine" else None,
                "uncertainty_px": quality,
                "scope": semantics,
            }
        )
        if len(posed) >= 18:
            break
    return posed


def _evolution_state(rel: dict) -> str:
    kind = rel["relation"]
    if kind == "relative_position_maintained_on_reference":
        return "reference_maintained"
    if kind == "relative_position_maintained_while_neighbor_changes":
        return "stationary_context"
    return kind if kind in CHANGE_STATES else "comotion"


def item_observations(item: dict, arm: str):
    groups = item["groups"][ARM_GROUP_MODE[arm]]
    for ordinal, raw in enumerate(item["arms"][arm]):
        pair = [groups[k] for k in raw["groups"]]
        yield {
            "key": ordinal,
            "pts": item["pts"],
            "indices": item["frame_indices"],
            "root": item["root"],
            "groups": raw["groups"],
            "state": _evolution_state(raw),
            "relation": raw["relation"],
            "scope": raw["scope"],
            "reference": raw["local_reference"] or (item["reference"].get("chosen") if raw["reference"] else None),
            "supports": [[item["points"][str(n)][:2] for n in g["points"]] for g in pair],
            "positions": raw["geometry"]["positions"],
            "geometry": raw["geometry"],
            "priority": sum(len(g["points"]) for g in pair),
        }


def track_bank(grays: list[np.ndarray], i: int, j: int, points):
    """Track intermediate native rasters across i..j without interpolation."""
    moved = np.asarray(points, np.float32).reshape(-1, 1, 2)
    path = [moved[:, 0].copy()]
    alive = np.ones(len(moved), bool)
    for n in range(i, j):
        newer, ok, appearance = cv2.calcOpticalFlowPyrLK(grays[n], grays[n + 1], moved, None, winSize=(13, 13), maxLevel=2)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(grays[n + 1], grays[n], newer, None, winSize=(13, 13), maxLevel=2)
        fb = np.linalg.norm(moved[:, 0] - back[:, 0], axis=1)
        height, width = grays[n].shape
        inside = ((newer[:, 0] > 3) & (newer[:, 0] < np.array([width - 4, height - 4]))).all(axis=1)
        alive &= (ok[:, 0] == 1) & (reverse[:, 0] == 1) & (fb < 0.70) & (appearance[:, 0] < 18) & inside
        moved = newer
        path.append(moved[:, 0].copy())
    return np.stack(path, axis=1), alive


def witness_pair(item: dict, grays: list[np.ndarray], obs: list[dict]) -> None:
    points = {}
    for row in obs:
        for g in row["supports"]:
            for pair in g:
                points.setdefault(tuple(pair[0]), pair)
    if not points:
        return
    starts = list(points)
    i, j = item["frame_indices"]
    paths, alive = track_bank(grays, i, j, starts)
    known = {p: path for p, path, ok in zip(starts, paths, alive, strict=True) if ok}
    for row in obs:
        row["paths"] = []
        for g in row["supports"]:
            supported = []
            for p, q in g:
                path = known.get(tuple(p))
                if path is not None and np.linalg.norm(path[-1] - q) <= 2.25:
                    supported.append(path.tolist())
            row["paths"].append(supported)
        row["witnessed"] = min(map(len, row["paths"])) >= 2


def shared_paths(left: dict, right: dict, limit: float = 2.1):
    if left["pts"][1] != right["pts"][0] or left["indices"][1] != right["indices"][0]:
        return []
    winners = []
    for swap in (False, True):
        rhs = right["paths"][::-1] if swap else right["paths"]
        found = []
        claimed = set()
        for l, r in zip(left["paths"], rhs, strict=True):
            if not l or not r:
                break
            a = np.asarray([path[-1] for path in l])
            b = np.asarray([path[0] for path in r])
            d = np.linalg.norm(a[:, None] - b[None, :], axis=2)
            candidates = sorted((d[ii, jj], int(ii), int(jj)) for ii, jj in np.argwhere(d <= limit))
            used0, used1, links = set(), set(), []
            for _, ii, jj in candidates:
                pt = tuple(b[jj])
                if ii not in used0 and jj not in used1 and pt not in claimed:
                    used0.add(ii)
                    used1.add(jj)
                    claimed.add(pt)
                    links.append((ii, jj))
            if len(links) < 2:
                break
            found.append(links)
        if len(found) == 2:
            winners.append((sum(map(len, found)), swap, found))
    if not winners or len(winners) == 2:
        return []
    return winners[0][1:]


def _compatible_evolution(left: dict, right: dict) -> bool:
    if left["state"] == right["state"] or {left["state"], right["state"]} <= {"stationary_context", "reference_maintained"}:
        return False
    if "reference_maintained" in (left["state"], right["state"]):
        return False
    for row in (left, right):
        if row["reference"] and row["state"] in CHANGE_STATES:
            if np.linalg.norm(np.subtract(row["geometry"]["relative_vector_after_xy"], row["geometry"]["image_relative_vector_after_xy"])) > 2.25:
                return False
    return True


def build_evolution(rows: list[dict]) -> dict:
    """Link witnessed R3/R4 observations across shared exact PTS into 2-span and 3-span chains."""
    endpoint: dict[int, list[dict]] = defaultdict(list)
    rejected = 0
    for obs in rows:
        if obs["witnessed"]:
            endpoint[obs["pts"][0]].append(obs)
        else:
            rejected += 1
    joined, extended = [], []
    attempts = 0
    for left in rows:
        if not left["witnessed"]:
            continue
        for right in endpoint[left["pts"][1]]:
            if not _compatible_evolution(left, right):
                continue
            attempts += 1
            link = shared_paths(left, right)
            if not link:
                continue
            swap, matches = link
            order = [1, 0] if swap else [0, 1]
            lhs = [[left["paths"][g][i] for i, _ in m] for g, m in enumerate(matches)]
            rhs = [[right["paths"][order[g]][j] for _, j in m] for g, m in enumerate(matches)]
            record = {
                "pts": left["pts"] + [right["pts"][1]],
                "states": [left["state"], right["state"]],
                "roots": [left["root"], right["root"]],
                "keys": [left["key"], right["key"]],
                "shared_point_counts": [len(m) for m in matches],
                "paths": [lhs, rhs],
                "scope": "discrete source observations; intermediate point support only",
            }
            joined.append(record)
            for third in endpoint[right["pts"][1]]:
                if not _compatible_evolution(right, third):
                    continue
                ext = shared_paths(right, third)
                if not ext:
                    continue
                second_swap, third_links = ext
                lookup = [dict(lnk) for lnk in third_links]
                propagated = [[(i, j, lookup[order[g]][j]) for i, j in m if j in lookup[order[g]]] for g, m in enumerate(matches)]
                if min(map(len, propagated)) < 2:
                    continue
                paths = [
                    [[left["paths"][g][i] for i, _, _ in m] for g, m in enumerate(propagated)],
                    [[right["paths"][order[g]][j] for _, j, _ in m] for g, m in enumerate(propagated)],
                    [[third["paths"][1 - order[g] if second_swap else order[g]][k] for _, _, k in m] for g, m in enumerate(propagated)],
                ]
                extended.append(
                    record
                    | {
                        "pts": record["pts"] + [third["pts"][1]],
                        "states": record["states"] + [third["state"]],
                        "roots": record["roots"] + [third["root"]],
                        "keys": record["keys"] + [third["key"]],
                        "shared_point_counts": [len(m) for m in propagated],
                        "paths": paths,
                    }
                )
                break
    return {"chains": joined, "extended": extended, "unwitnessed_relations": rejected, "join_attempts": attempts}


def link_observation(row: dict, pane: str, root: str, ordinal: int, identity: list[str]) -> dict:
    """Create a Figure 1/Figure 2 evidence route link with explicit physical_identity='unknown'."""
    return {
        "id": f"{root}:{pane}:{ordinal}",
        "channel": pane,
        "root": root,
        "source_frame_ids": identity,
        "measurement": row,
        "physical_identity": "unknown",
    }


def compute_relations(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    runtime_root: str | Path | None = None,
    enabled: tuple[str, ...] | list[str] = RELATION_OPTIONS,
    scale: str = "scale",
    source_binding: tuple[dict, list[dict]] | None = None,
    bounds_pts: list[int] | None = None,
    root_cache: Path | None = None,
    enabled_evolution_arms: tuple[str, ...] | None = None,
    include_catalogue_addresses: bool = False,
    shared_rasters: dict[int, np.ndarray] | None = None,
    shared_grays: dict[int, np.ndarray] | None = None,
    roi: list[int] | None = None,
    relation_spatial_mode: str = "global",
) -> dict:
    """Compute R0/R1/R3/R4 local measurements, E discrete evolution, and routes.json over manifest.json."""
    enabled_set = set(enabled)
    invalid = enabled_set - {*RELATION_OPTIONS, "R1"}
    if invalid:
        raise ValueError(f"Unsupported relation channels: {sorted(invalid)}")
    if relation_spatial_mode not in ("global", "guarded_roi"):
        raise ValueError(f"Unsupported relation_spatial_mode: {relation_spatial_mode!r}")

    video = Path(video_path).resolve()
    out = Path(out_dir).resolve()
    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {out}; run index_full_source first.")

    rt = resolve_visureach_runtime(runtime_root)
    _attach_runtime_paths(rt)
    from local_observation import correspond, fit
    from p1.core import quality

    cv2.setNumThreads(1)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    scoped = source_binding is not None
    stream, clock = source_binding if scoped else probe_source(video)
    source_hash = stream["sha256"] if scoped else digest(video)
    if source_hash != manifest["video_sha256"]:
        raise ValueError("Source video SHA-256 mismatch against manifest.json")
    if stream["time_base"] != manifest["time_base"] or [p["pts"] for p in clock] != [p["pts"] for p in manifest["pool"]]:
        raise ValueError("Source clock mismatch against manifest.json pool")

    size = (320, max(8, round(320 * stream["height"] / stream["width"])))
    roi_info = roi_to_analysis(roi, stream["width"], stream["height"], size[0]) if roi is not None else None
    guarded_box = None
    guarded_pad = 0
    if roi_info is None:
        relation_spatial_scope = "full_frame_global"
    elif {"R4", "E"} & enabled_set:
        relation_spatial_scope = "full_frame_forced_for_R4_E" if relation_spatial_mode == "guarded_roi" else "full_frame_global"
    elif relation_spatial_mode == "guarded_roi":
        guarded_pad = 152 if (enabled_set & {"R1", "R3"}) else 82
        ax0, ay0, ax1, ay1 = roi_info["roi_analysis_bounds"]
        gx0 = (max(0, ax0 - guarded_pad) // 24) * 24
        gy0 = (max(0, ay0 - guarded_pad) // 24) * 24
        gx1 = min(size[0], ((min(size[0], ax1 + guarded_pad) + 23) // 24) * 24)
        gy1 = min(size[1], ((min(size[1], ay1 + guarded_pad) + 23) // 24) * 24)
        if gx0 == 0 and gy0 == 0 and gx1 == size[0] and gy1 == size[1]:
            relation_spatial_scope = "full_frame_global"
        else:
            guarded_box = [gx0, gy0, gx1, gy1]
            relation_spatial_scope = "guarded_roi_optional"
    else:
        relation_spatial_scope = "full_frame_global"

    points = [frame_id(source_hash, r["frame"], r["pts"], stream["time_base"]) for r in clock]
    lo, hi = select_bounds(clock, bounds_pts)
    windows = support_windows(clock, [lo, hi])
    evolution_arms = set(enabled_evolution_arms or ()) if scoped else enabled_set & {"R3", "R4"}
    comparison = comparison_plan(clock, scale) if not scoped or enabled_set - {"spatial"} else {}
    by_pair: dict[tuple[int, int], list[str]] = defaultdict(list)
    for name, pairs in comparison.items():
        for pair in pairs:
            by_pair[pair].append(name)
    spatial_ordinals = {
        i for i, row in enumerate(clock) if "spatial" in enabled_set and int(row["seconds"] // 30) in windows
    }
    evolution_windows = windows | {
        int(clock[i]["seconds"] // 30)
        for (i, j), modes in by_pair.items()
        if {"near", "long"}.intersection(modes) and clock[i]["pts"] <= hi and clock[j]["pts"] >= lo
    }
    emit, evolution_pairs, ordinals = set(), set(), set(spatial_ordinals)
    for (i, j), modes in by_pair.items():
        p, q = clock[i]["pts"], clock[j]["pts"]
        if p <= hi and q >= lo:
            if enabled_set & {"R1", "R3", "R4"} or ("R0" in enabled_set and "near" in modes):
                emit.add((i, j))
                ordinals.update((i, j))
        # First-success 3-span extension ordering depends on all near/long edges
        # in the original clock window. Other windows cannot share a PTS.
        if "E" in enabled_set and evolution_arms and {"near", "long"}.intersection(modes):
            if int(clock[i]["seconds"] // 30) in evolution_windows:
                evolution_pairs.add((i, j))
                ordinals.update(range(i, j + 1))

    requested = sorted(ordinals) if scoped else list(range(len(clock)))
    if scoped:
        if root_cache is not None:
            raster_dir = (root_cache.parent / "rasters") if root_cache.name == "relation" else (root_cache / "raster")
            fallback = (root_cache / "raster", root_cache.parent / "catalogue-pixels")
        else:
            raster_dir = None
            fallback = ()
        rasters, decoded_count = read_rasters(
            video, size, requested, raster_dir, pix_fmt="bgr24", shared_pool=shared_rasters, fallback_dirs=fallback,
        )
    else:
        rasters = dict(enumerate(raster_stream(video, size, len(clock))))
        decoded_count = len(rasters)

    grays: dict[int, np.ndarray] = {}
    for idx, bgr in rasters.items():
        if shared_grays is not None and idx in shared_grays:
            grays[idx] = shared_grays[idx]
        else:
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            grays[idx] = g
            if shared_grays is not None:
                shared_grays[idx] = g

    if guarded_box is not None:
        gx0, gy0, gx1, gy1 = guarded_box
        work_grays = {idx: g[gy0:gy1, gx0:gx1] for idx, g in grays.items()}
        active_cache_root = (root_cache / f"guarded-{roi_info['roi_digest']}-pad{guarded_pad}") if root_cache is not None else None
    else:
        gx0, gy0 = 0, 0
        work_grays = grays
        active_cache_root = root_cache

    params = Parameters()

    def phase_fn(a, b):
        m = pair_metrics(a, b, params)
        return {k: m[k] for k in ("dx", "dy", "registration_valid", "motion_supported", "residual_ratio")}

    reads: Counter = Counter()
    store = _WindowRelationStore(active_cache_root, reads)
    dirty_by_win: dict[int, dict[str, dict]] = defaultdict(dict)
    cache: dict = {}
    items: list[dict] = []
    e_rows: dict[str, list[dict]] = defaultdict(list)

    for (i, j), modes in sorted(by_pair.items()):
        dt = clock[j]["seconds"] - clock[i]["seconds"]
        p, q = clock[i]["pts"], clock[j]["pts"]
        roots = [points[i], points[j]]
        root = "|".join(roots) + ":cr02_correspondence"
        if scoped and (i, j) not in emit and (i, j) not in evolution_pairs:
            continue
        outputs = enabled_set if not scoped or (i, j) in emit else set()
        witness_arms = evolution_arms if (i, j) in evolution_pairs else set()
        active_arms = outputs | witness_arms
        need_tracks = not scoped or bool(active_arms & {"R1", "R3", "R4"})

        win = int(clock[i]["seconds"] // 30)
        pair_key = f"{i}-{j}"
        win_store = store.get_window(win)
        cached_pair = win_store.get(pair_key, {})

        a, b, error, methods = np.empty((0, 2)), np.empty((0, 2)), np.empty(0), np.empty(0, np.uint8)
        counts = {}
        if need_tracks:
            if "tracks" in cached_pair:
                saved, counts = cached_pair["tracks"]
                a, b, error, methods = _decode_tracks(saved)
                reads["tracks_reused"] += 1
            else:
                legacy_track = active_cache_root / f"tracks-{i}-{j}.json.gz" if active_cache_root is not None else None
                loaded_legacy = False
                if legacy_track is not None and legacy_track.is_file():
                    try:
                        with gzip.open(legacy_track, "rt", encoding="utf-8") as handle:
                            saved, counts = json.load(handle)
                        a, b, error, methods = _decode_tracks(saved)
                        loaded_legacy = True
                        reads["tracks_reused"] += 1
                    except (OSError, gzip.BadGzipFile, json.JSONDecodeError, ValueError):
                        reads["corrupt_cache_segments_discarded"] += 1
                if not loaded_legacy:
                    a, b, error, methods, counts = source_tracks(work_grays, i, j, cache, correspond, dt)
                    if guarded_box is not None and len(a):
                        offset = np.array([gx0, gy0], dtype=a.dtype)
                        a = a + offset
                        b = b + offset
                    dirty_by_win[win].setdefault(pair_key, {})["tracks"] = [_encode_tracks(a, b, error, methods), counts]
                    reads["tracks_computed"] += 1

        move = np.linalg.norm(b - a, axis=1)
        active = len(move) > 0 and int(np.count_nonzero(move >= 1.65)) >= 3

        plain: list[dict] = []
        coherent: list[dict] = []
        arms: dict[str, list[dict]] = {}
        ref: dict = {}

        if not active:
            if need_tracks:
                reads["inactive_pairs_skipped"] += 1
            if not scoped or "R1" in active_arms:
                arms["R1"] = []
            for arm in ("R3", "R4"):
                if arm in active_arms:
                    arms[arm] = []
                    if arm == "R4":
                        ref = {"status": "no_measured_motion"}
        else:
            if not scoped or "R1" in active_arms:
                if "spatial_groups" in cached_pair:
                    plain = cached_pair["spatial_groups"]
                    reads["spatial_groups_reused"] += 1
                else:
                    plain = describe_groups(a, b, error, methods, "spatial")
                    dirty_by_win[win].setdefault(pair_key, {})["spatial_groups"] = plain
                    reads["spatial_groups_computed"] += 1
                if "R1" in cached_pair:
                    arms["R1"] = cached_pair["R1"]
                    reads["R1_reused"] += 1
                else:
                    arms["R1"] = relation_rows(plain, a, b, None, None, fit)
                    dirty_by_win[win].setdefault(pair_key, {})["R1"] = arms["R1"]
                    reads["R1_computed"] += 1

            if {"R3", "R4"} & active_arms:
                if "coherent" in cached_pair:
                    coherent = cached_pair["coherent"]
                    reads["coherent_groups_reused"] += 1
                else:
                    legacy_group = active_cache_root / f"groups-{i}-{j}.json.gz" if active_cache_root is not None else None
                    loaded_legacy_g = False
                    if legacy_group is not None and legacy_group.is_file():
                        try:
                            with gzip.open(legacy_group, "rt", encoding="utf-8") as handle:
                                coherent = json.load(handle)
                            loaded_legacy_g = True
                            reads["coherent_groups_reused"] += 1
                        except (OSError, gzip.BadGzipFile, json.JSONDecodeError, ValueError):
                            reads["corrupt_cache_segments_discarded"] += 1
                    if not loaded_legacy_g:
                        coherent = describe_groups(a, b, error, methods, "coherent")
                        dirty_by_win[win].setdefault(pair_key, {})["coherent"] = coherent
                        reads["coherent_groups_computed"] += 1

            for arm in ("R3", "R4"):
                if arm not in active_arms:
                    continue
                if arm in cached_pair:
                    arms[arm], reference = cached_pair[arm]
                    reads[f"{arm}_reused"] += 1
                else:
                    legacy_arm = active_cache_root / f"{arm}-{i}-{j}.json.gz" if active_cache_root is not None else None
                    loaded_legacy_a = False
                    if legacy_arm is not None and legacy_arm.is_file():
                        try:
                            with gzip.open(legacy_arm, "rt", encoding="utf-8") as handle:
                                arms[arm], reference = json.load(handle)
                            loaded_legacy_a = True
                            reads[f"{arm}_reused"] += 1
                        except (OSError, gzip.BadGzipFile, json.JSONDecodeError, ValueError):
                            reads["corrupt_cache_segments_discarded"] += 1
                    if not loaded_legacy_a:
                        reference, hulls = ({}, None)
                        if arm == "R4":
                            reference, hulls = reference_model(a, b, grays[i].shape, grays[i], grays[j], phase_fn)
                        arms[arm] = relation_rows(coherent, a, b, reference if arm == "R4" else None, hulls, fit)
                        dirty_by_win[win].setdefault(pair_key, {})[arm] = [arms[arm], reference]
                        reads[f"{arm}_computed"] += 1
                if arm == "R4":
                    ref = reference

        relevant = {k for g in plain + coherent for k in g["points"]}
        item = {
            "pts": [p, q],
            "frame_indices": [i, j],
            "root": root,
            "span_seconds": dt,
            "modes": modes,
            "source_frame_ids": roots,
            "correspondence": counts,
            "points": {str(k): [a[k].tolist(), b[k].tolist(), int(methods[k]), float(error[k])] for k in sorted(relevant)},
            "groups": {"spatial": plain, "coherent": coherent},
            "arms": arms,
            "reference": ref,
        }
        if "R0" in outputs and "near" in modes:
            if "R0" in cached_pair:
                status, r0 = cached_pair["R0"]
                reads["R0_reused"] += 1
            else:
                status, r0 = fit_point_support(work_grays[i], work_grays[j])
                if guarded_box is not None and r0:
                    translated = []
                    for entry in r0:
                        copy_row = dict(entry)
                        copy_row["before"] = [[pt[0] + gx0, pt[1] + gy0] for pt in entry["before"]]
                        copy_row["after"] = [[pt[0] + gx0, pt[1] + gy0] for pt in entry["after"]]
                        translated.append(copy_row)
                    r0 = translated
                dirty_by_win[win].setdefault(pair_key, {})["R0"] = [status, r0]
                reads["R0_pair_attempts"] += 1
            item["R0"] = {"state": status, "measurements": r0, "root": "|".join(roots) + ":cr01_point_pair"}

        if len(dirty_by_win[win]) >= _BUNDLE_FLUSH_BATCH:
            store.flush_dirty(win, dirty_by_win[win])

        if witness_arms:
            observations = {k: list(item_observations(item, k)) for k in ("R3", "R4") if k in witness_arms and k in arms}
            combined = [o for arm_obs in observations.values() for o in arm_obs]
            if combined:
                witness_pair(item, grays, combined)
                reads["E_tracking_pair_calls"] += 1
                reads["E_intermediate_raster_reuses"] += max(0, j - i - 1)
                for k, arm_obs in observations.items():
                    e_rows[k].extend(arm_obs)
        if scoped:
            item["arms"] = {k: v for k, v in arms.items() if k in outputs}
        if not scoped or (i, j) in emit:
            items.append(item)

    for win, dirty in dirty_by_win.items():
        if dirty:
            store.flush_dirty(win, dirty)
    store.compact_all()

    evol = {k: build_evolution(rows) for k, rows in e_rows.items()}
    domains: list[dict] = []
    if "spatial" in enabled_set:
        windows: dict[int, list[dict]] = defaultdict(list)
        for i, r in enumerate(clock):
            if scoped and i not in spatial_ordinals:
                continue
            windows[int(r["seconds"] // 30)].append(
                {
                    "pts": r["pts"],
                    "source_frame": i,
                    "t": r["seconds"],
                    "time_base": stream["time_base"],
                    "rgb": rasters[i],
                    "gray": grays[i],
                    "frame_id": points[i],
                    "native_size": [stream["width"], stream["height"]],
                }
                | quality(grays[i])
            )
        for fs in windows.values():
            study = SpatialStudy(fs)
            _, trace = paired_endpoints(fs, {"sha256": source_hash}, measure=study)
            domains.extend(node for node in study.arms["C"]
                           if not scoped or lo <= node["measurement"]["target_pts"] <= hi)
            reads.update(study.operations)
            reads["spatial_comparison_pairs"] += len({tuple(row["pts"]) for row in trace})
    domains_by_pts: dict[str, list[dict]] = defaultdict(list)
    for node in domains:
        domains_by_pts[str(node["measurement"]["target_pts"])].append(node)

    proposal_rows: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        for pane, rows in item["arms"].items():
            for k, row in enumerate(rows):
                route = link_observation(row, pane, item["root"], k, item["source_frame_ids"])
                route["pts"] = item["pts"]
                for p in item["pts"]:
                    proposal_rows[str(p)].append(route)
        for k, row in enumerate(item.get("R0", {}).get("measurements", ())):
            route = link_observation(row, "R0", item["R0"]["root"], k, item["source_frame_ids"])
            route["pts"] = item["pts"]
            for p in item["pts"]:
                proposal_rows[str(p)].append(route)

    evolution_rows: list[dict] = []
    seen = set()
    revisions = {p["pts"]: p for p in manifest["pool"]}
    for pane, result in evol.items():
        for row in result["chains"] + result["extended"]:
            if scoped and (row["pts"][0] > hi or row["pts"][-1] < lo):
                continue
            key = (pane, tuple(row["pts"]), tuple(row["roots"]), tuple(row["keys"]))
            if key in seen:
                continue
            seen.add(key)
            ident = sha256(json.dumps(key, separators=(",", ":")).encode("utf-8")).hexdigest()
            evolution_rows.append(
                {
                    "id": ident,
                    "channel": pane,
                    "pts": row["pts"],
                    "roots": row["roots"],
                    "states": row["states"],
                    "shared_point_counts": row["shared_point_counts"],
                    "scope": row["scope"],
                    "frame_ids": [revisions[p]["frame_id"] for p in row["pts"]],
                    **({"catalogue_addresses": [p for p in row["pts"] if revisions[p]["in_catalog"]]}
                       if not scoped or include_catalogue_addresses else {"catalogue_address_status": "uncomputed"}),
                }
            )

    routes_doc = {
        "schema": 1,
        "source_sha256": source_hash,
        "time_base": stream["time_base"],
        "coordinate_scope": COORDINATE_SCOPE,
        "grid_size": list(size),
        "native_size": [stream["width"], stream["height"]],
        "enabled": sorted(enabled_set),
        "per_pts": dict(proposal_rows),
        "domains_by_pts": dict(domains_by_pts),
        "evolution": evolution_rows,
    }
    _dump_json(out / "routes.json", routes_doc)
    _dump_gzip(out / "measurements.json.gz", {"source_sha256": source_hash, "time_base": stream["time_base"], "grid_size": list(size), "comparisons": items, "evolution": evol})
    receipt = {
        "source_sha256": source_hash,
        "time_base": stream["time_base"],
        "raster_count": len(rasters),
        "raster_emitted_by_decoder": decoded_count,
        "unique_comparison_roots": len(items),
        "plans": {k: len(v) for k, v in comparison.items()},
        "stage_counts": dict(reads),
        "rows": dict(
            Counter(k for z in items for k, v in z["arms"].items() for _ in v)
            + Counter({"R0": sum(len(z.get("R0", {}).get("measurements", ())) for z in items)})
        ),
        "spatial_records": len(domains),
        "evolution_records": len(evolution_rows),
    }
    if scoped:
        cov_extra = {
            "capabilities": sorted(enabled_set),
            "comparison_roots": [row["root"] for row in items],
            "relation_spatial_scope": relation_spatial_scope,
            "default_replaced": False,
        }
        if roi_info is not None:
            cov_extra["roi_native_xywh"] = roi_info["roi_native_xywh"]
            cov_extra["roi_analysis_bounds"] = roi_info["roi_analysis_bounds"]
            if guarded_box is not None:
                cov_extra["guarded_region_analysis_xywh"] = [guarded_box[0], guarded_box[1], guarded_box[2] - guarded_box[0], guarded_box[3] - guarded_box[1]]
                cov_extra["support_neighborhood_px"] = guarded_pad
                cov_extra["local_feature_quota_note"] = "GFTT/SIFT feature quotas are allocated inside the guarded ROI; NOT strictly identical to global R0/R3."
            else:
                cov_extra["actual_computed_region_analysis_xywh"] = [0, 0, size[0], size[1]]
                cov_extra["actual_computed_region_native_xywh"] = [0, 0, stream["width"], stream["height"]]
                cov_extra["global_shared_context"] = ["full_frame_correspondence", "full_frame_heldout_reference", "full_frame_spatial_study"]
        receipt["coverage"] = coverage(
            [lo, hi], [clock[i]["pts"] for i in requested],
            [row["pts"] for row in clock if lo <= row["pts"] <= hi],
            **cov_extra,
        )
    receipt["relation_spatial_scope"] = relation_spatial_scope
    _dump_json(out / "relations-receipt.json", receipt)
    return receipt
