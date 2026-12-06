"""DACF cumulative-MAD gap planning (advisory/experimental) and AMR scope refinement."""

from bisect import bisect_left, bisect_right
from math import exp

import numpy as np

from .clock import probe_source


def cumulative_mad(samples: list[int], times: dict[int, float], measure_fn, max_gap: float):
    """Build discrete cumulative-MAD change coordinates along contiguous source spans."""
    positions = {samples[0]: (0, 0.0)}
    edges = []
    for a, b in zip(samples, samples[1:]):
        component, coordinate = positions[a]
        value = measure_fn(a, b)
        valid = value is not None and 0 < times[b] - times[a] <= max_gap
        positions[b] = (component, coordinate + value) if valid else (component + 1, 0.0)
        edges.append({"pts": [a, b], "value": value, "applicable": valid, "component": positions[b][0]})
    total = sum(e["value"] for e in edges if e["applicable"])
    return positions, edges, total


def _delta(positions, a, b):
    ca, xa = positions[a]
    cb, xb = positions[b]
    return xb - xa if ca == cb else None


def _gaussian_profile(x, support, sigma):
    return [float(np.exp(-0.5 * ((x - support) / s) ** 2).sum()) for s in sigma]


def ranked_gaps(positions, samples, observed, times, native, bounds, sigma=(0.015, 0.03, 0.06), kde=False):
    """Rank uninspected intervals by cumulative-MAD gap width without fabricating unseen coordinates."""
    refs = {}
    for pts in sorted(observed & positions.keys()):
        component, x = positions[pts]
        refs.setdefault(component, []).append(x)
    refs = {key: np.asarray(values) for key, values in refs.items()}
    candidates = []
    for key, lo, hi in bounds:
        window = samples[bisect_left(samples, lo) : bisect_right(samples, hi)]
        boundaries = {lo, hi}
        for a, b in zip(window, window[1:]):
            if positions[a][0] != positions[b][0]:
                boundaries.update((a, b))
        anchors = sorted((boundaries | observed) & set(window))
        for a, b in zip(anchors, anchors[1:]):
            gap = _delta(positions, a, b)
            if gap is None or gap <= 1e-12:
                continue
            component, x = positions[a]
            support = refs.get(component, np.array([]))
            if not len(support):
                continue
            midpoint = (times[a] + times[b]) / 2
            idx = bisect_left(samples, a, 0)
            inner = samples[idx + 1 : bisect_left(samples, b)]
            if inner:
                probes = [
                    (
                        p,
                        abs(positions[p][1] - support).min(),
                        _gaussian_profile(positions[p][1], support, sigma) if kde else None,
                    )
                    for p in inner
                ]
                pts, coverage, density = max(
                    probes,
                    key=lambda m: ((-m[2][1] if kde else m[1]), m[1], -abs(times[m[0]] - midpoint), -m[0]),
                )
                measured = True
            else:
                interior = native[bisect_right(native, a) : bisect_left(native, b)]
                if not interior:
                    continue
                pts = min(interior, key=lambda p: (abs(times[p] - midpoint), p))
                coverage = gap / 2
                density = (
                    [
                        max(u, v)
                        for u, v in zip(
                            _gaussian_profile(x, support, sigma),
                            _gaussian_profile(positions[b][1], support, sigma),
                        )
                    ]
                    if kde
                    else None
                )
                measured = False
            candidates.append(
                {
                    "root": key,
                    "bounds": [a, b],
                    "pts": pts,
                    "gap": gap,
                    "coverage": float(coverage),
                    "density": density,
                    "measured_coordinate": measured,
                    "state": "measured_candidate" if measured else "midpoint_probe_coordinate_unknown",
                }
            )
    if not candidates:
        return None, []
    selected = max(candidates, key=lambda m: ((-m["density"][1] if kde else m["coverage"]), m["gap"], -m["pts"]))
    return selected, candidates


def plan_dacf_gap(manifest: dict, scan_doc: dict, *, max_gap: float = 0.32) -> dict:
    """Plan an advisory DACF blind gap investigation over manifest + low_level_scan (experimental)."""
    pool = manifest["pool"]
    times = {int(r["pts"]): float(r["seconds"]) for r in pool}
    pts = sorted(times)
    if len(pts) < 2:
        raise ValueError("Need at least two sampled timestamps for DACF gap planning")
    score = {tuple(edge["pts"]): edge["raw_mad"] for edge in scan_doc["edges"]}
    coords, edges, total = cumulative_mad(pts, times, lambda a, b: score.get((a, b)), max_gap)
    catalog = [int(r["pts"]) for r in pool if r.get("in_catalog")]
    if catalog:
        anchors = sorted({catalog[round(i * (len(catalog) - 1) / 7)] for i in range(min(8, len(catalog)))} | {pts[0], pts[-1]})
    else:
        anchors = sorted({pts[0], pts[-1]})
    selected, candidates = ranked_gaps(
        coords, pts, set(anchors), times, pts, [("source", pts[0], pts[-1])], (0.015, 0.03, 0.06), False
    )
    fallback = selected is None
    if fallback:
        choices = [(p, q) for p, q in zip(anchors, anchors[1:]) if any(p < r < q for r in pts)]
        lo, hi = max(choices, key=lambda p: times[p[1]] - times[p[0]]) if choices else (pts[0], pts[-1])
    else:
        lo, hi = selected["bounds"]
    inside = [edge for edge in scan_doc["edges"] if lo <= edge["pts"][0] < edge["pts"][1] <= hi]
    best = max(inside, key=lambda e: max(e["tile_mad"])) if inside else None
    roi = None
    if best is not None:
        tile = int(np.argmax(best["tile_mad"]))
        width, height = manifest["probe"]["width"], manifest["probe"]["height"]
        scan_w, scan_h = scan_doc["analysis_size"]
        ys = np.cumsum([0, *map(len, np.array_split(np.arange(scan_h), 4))])
        xs = np.cumsum([0, *map(len, np.array_split(np.arange(scan_w), 6))])
        y, x = divmod(tile, 6)
        px = round(xs[max(0, x - 1)] * width / scan_w)
        py = round(ys[max(0, y - 1)] * height / scan_h)
        rx = round(xs[min(6, x + 2)] * width / scan_w)
        ry = round(ys[min(4, y + 2)] * height / scan_h)
        roi = [int(px), int(py), int(rx - px), int(ry - py)]
    return {
        "status": "experimental",
        "advisory_only": True,
        "source_sha256": manifest["video_sha256"],
        "time_base": manifest["time_base"],
        "total_cumulative_raw_mad": total,
        "inapplicable_links": sum(not e["applicable"] for e in edges),
        "initial_anchors": anchors,
        "candidates": candidates,
        "selected": selected,
        "fallback_to_time": fallback,
        "scope_bounds_pts": [lo, hi],
        "native_roi": roi,
        "roi_peak_adjacent_comparison": best,
    }


def _boxes_intersect(a, b) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def range_candidates(native_rows: dict[int, dict], seed_pts: int | None, *, carrier: str = "D2") -> dict | None:
    """Investigate local temporal + spatial ROI scope around an existing measurement seed without extra kernel calls."""
    if seed_pts is None or seed_pts not in native_rows:
        return None
    ref = native_rows[seed_pts]["properties"][carrier]
    roi = ref["boxes"][0] if ref.get("boxes") else None
    if not roi:
        return None
    t_map = {p: float(row["clock"][1]) for p, row in native_rows.items()}
    basis = [t_map[p] for p in [seed_pts, *ref.get("compare_pts", ())] if p in t_map]
    lo, hi = min(basis) - 0.35, max(basis) + 0.35
    inspected = sorted(p for p in native_rows if lo <= t_map[p] <= hi)
    positives = [
        p for p in inspected if any(_boxes_intersect(roi, box) for box in native_rows[p]["properties"][carrier].get("boxes", ()))
    ]
    return {
        "seed_pts": seed_pts,
        "seed_roots": ref.get("roots", []),
        "roi": roi,
        "context_range_seconds": [max(lo, min(t_map.values())), min(hi, max(t_map.values()))],
        "inspected_pts": inspected,
        "passed_pts": positives,
        "unknown_pts": [p for p in inspected if native_rows[p]["properties"][carrier]["value"] is None],
        "scoped_root_count": len(
            {(native_rows[p]["scope"], r) for p in inspected for r in native_rows[p]["properties"][carrier].get("roots", ())}
        ),
        "new_kernel_calls": 0,
    }


def refine_amr_scope(
    video_path: str,
    bounds_pts: tuple[int, int] | list[int],
    *,
    roi: list[int] | None = None,
    scope_id: str = "amr-scope",
    level: str = "time",
    source_binding=None,
) -> dict:
    """Produce a scoped AMR refinement record bounded to native source PTS with zero auto-attachments."""
    if level not in ("time", "space", "nested"):
        raise ValueError(f"AMR refinement level must be 'time', 'space', or 'nested', got {level!r}")
    lo, hi = int(bounds_pts[0]), int(bounds_pts[1])
    if lo > hi:
        raise ValueError(f"Invalid bounds_pts {bounds_pts!r}")
    stream, clock = source_binding if source_binding is not None else probe_source(video_path)
    inside = [row for row in clock if lo <= row["pts"] <= hi]
    if roi is not None:
        x, y, w, h = [int(v) for v in roi]
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > stream["width"] or y + h > stream["height"]:
            raise ValueError(f"ROI {roi!r} exceeds native frame bounds {stream['width']}x{stream['height']}")
    return {
        "scope_id": scope_id,
        "level": level,
        "source_sha256": stream["sha256"],
        "time_base": stream["time_base"],
        "bounds_pts": [lo, hi],
        "roi": roi,
        "candidate_pts": [row["pts"] for row in inside],
        "candidate_frames": inside,
        "automatic_attachments": 0,
    }
