"""Read-only multi-view projections over catalog, manifest, and relation routes (zero image decoding)."""

from collections import defaultdict, deque
import math
from pathlib import Path


def _catalog_entries(catalog_doc: dict | list) -> list[dict]:
    if isinstance(catalog_doc, list):
        return catalog_doc
    return list(catalog_doc.get("frames", catalog_doc.get("catalog", ())))


def _distinct(seq):
    seen = set()
    out = []
    for item in seq:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _js_round(value: float) -> int:
    return int(math.floor(value + 0.5))


def _spread(input_rows):
    rows = list(input_rows)
    n = len(rows)
    if n < 3:
        return rows
    out = [rows[0], rows[-1]]
    pending = deque([(0, n - 1)])
    while pending:
        lo, hi = pending.popleft()
        if hi - lo < 2:
            continue
        mid = _js_round((lo + hi) / 2.0)
        out.append(rows[mid])
        pending.append((lo, mid))
        pending.append((mid, hi))
    return out


def _rotate(lists):
    if not lists:
        return []
    result = []
    seen = set()
    limit = max((len(lst) for lst in lists), default=0)
    for i in range(limit):
        for lst in lists:
            if i < len(lst) and lst[i] not in seen:
                seen.add(lst[i])
                result.append(lst[i])
    return result


def _scoped_cell(box, width: float, height: float):
    if not box or len(box) != 4 or width <= 0 or height <= 0:
        return None
    x, y, w, h = box
    col = max(0, min(2, math.floor(3.0 * (x + w / 2.0) / width)))
    row = max(0, min(1, math.floor(2.0 * (y + h / 2.0) / height)))
    return row * 3 + col


def _cr05_catalogue_views(catalog_doc: dict | list, manifest_doc: dict) -> dict[str, list[int]]:
    rows = _catalog_entries(catalog_doc)
    contract = catalog_doc.get("coordinate_contract", {}) if isinstance(catalog_doc, dict) else {}
    probe = manifest_doc.get("probe", {})
    analysis_size = contract.get("analysis_size")
    if analysis_size and len(analysis_size) == 2:
        width, height = analysis_size
    else:
        w0 = probe.get("width", 320)
        h0 = probe.get("height", 180)
        width, height = 320, _js_round(h0 * 320.0 / w0) if w0 else 180

    t_start = manifest_doc.get("start", rows[0]["t"] if rows else 0.0)
    t_end = manifest_doc.get("end", rows[-1]["t"] if rows else t_start)
    span = max(float(t_end) - float(t_start), 1e-9)

    all_pts = [int(f["pts"]) for f in rows]
    temporal: dict[int, list[int]] = {}
    dims: dict[str, list[int]] = {}
    cells: dict[int, list[int]] = {}
    roots: dict[str, list[int]] = {}
    comparisons: dict[str, list[list[int]]] = {}

    for frame in rows:
        pts = int(frame["pts"])
        t_val = float(frame.get("t", frame.get("seconds", t_start)))
        bin_idx = min(3, max(0, math.floor(4.0 * (t_val - float(t_start)) / span)))
        temporal.setdefault(bin_idx, []).append(pts)
        for nom in frame.get("nominations", ()):
            dims.setdefault(str(nom["dimension_id"]), []).append(pts)
            cell = _scoped_cell(nom.get("applicable_region"), width, height)
            if cell is not None:
                cells.setdefault(cell, []).append(pts)
            for eroot in nom.get("evidence_root_ids", ()):
                roots.setdefault(eroot, []).append(pts)
            endpoints = sorted(_distinct(int(fid.split(":")[2]) for fid in nom.get("comparison_frame_ids", ())))
            if len(endpoints) >= 2:
                key = f"{endpoints[0]}/{endpoints[-1]}"
                comparisons.setdefault(key, []).append(endpoints)

    ordered_lists = sorted(comparisons.items(), key=lambda kv: int(kv[0].split("/")[0]))
    scoped_roots = [u for u in (_distinct(v) for v in roots.values()) if len(u) > 1]
    by_roots = [p for x in _spread(scoped_roots) for p in ([x[0], x[-1]] + _spread(x))]
    by_endpoints = [p for _, s in _spread(ordered_lists) for p in ([s[0][0], s[0][-1]] + _spread(s[0]))]

    views = {
        "time": _spread(all_pts),
        "dimension": _rotate([_spread(_distinct(s)) for _, s in sorted(dims.items())]),
        "temporal_ranges": _rotate([_spread(v) for v in temporal.values()]),
        "spatial": _rotate([_spread(_distinct(s)) for _, s in sorted(cells.items())]),
        "common_root": by_roots,
        "endpoints": by_endpoints,
    }
    views["combined"] = _rotate(
        [views["temporal_ranges"], views["dimension"], views["endpoints"], views["spatial"], views["common_root"]]
    )
    allowed = set(all_pts)
    return {k: _distinct(p for p in v if p in allowed) for k, v in views.items()}


def _cr05_evolution_orders(evolution: list[dict], routes_doc: dict) -> dict:
    per_pts = routes_doc.get("per_pts", {})
    grid_size = routes_doc.get("grid_size", [320, 180])
    by_root_chan = {}
    for items in per_pts.values():
        for r in items:
            by_root_chan[(r.get("root"), r.get("channel"))] = r

    runtime_rows = []
    for ev in evolution:
        pts = list(ev.get("pts", ()))
        roots = list(ev.get("roots", ()))
        channel = ev.get("channel")
        route = by_root_chan.get((roots[0] if roots else None, channel))
        pos = ((route or {}).get("measurement", {}).get("geometry", {}) or {}).get("positions", [None])[0]
        if pos and len(pos) == 2:
            actual_box = [
                min(pos[0][0], pos[1][0]),
                min(pos[0][1], pos[1][1]),
                abs(pos[0][0] - pos[1][0]),
                abs(pos[0][1] - pos[1][1]),
            ]
        else:
            actual_box = None
        domain = _scoped_cell(actual_box, grid_size[0], grid_size[1])
        shared_counts = ev.get("shared_point_counts") or [0]
        runtime_rows.append(
            {
                "sequence_id": ev.get("id", ""),
                "pts": pts,
                "roots": roots,
                "states": list(ev.get("states", ())),
                "channel": channel,
                "shared": min(shared_counts),
                "domain": domain,
            }
        )

    sequences: dict[str, list[dict]] = {}
    spaces: dict[str, list[dict]] = {}
    for row in runtime_rows:
        seq_key = f"{row['pts']}|{row['states']}"
        sequences.setdefault(seq_key, []).append(row)
        dom_key = "unknown" if row["domain"] is None else str(row["domain"])
        spaces.setdefault(dom_key, []).append(row)

    ordered_sequences = list(sequences.values())
    by_domain_rows = []
    seen_ids = set()
    spread_spaces = [_spread(v) for v in spaces.values()]
    for i in range(max((len(lst) for lst in spread_spaces), default=0)):
        for lst in spread_spaces:
            if i < len(lst) and lst[i]["sequence_id"] not in seen_ids:
                seen_ids.add(lst[i]["sequence_id"])
                by_domain_rows.append(lst[i])
    by_evidence = sorted(runtime_rows, key=lambda r: (-r["shared"], r["pts"][0] if r["pts"] else 0, r["sequence_id"]))
    return {
        "endpoint_sequence": [g[0]["sequence_id"] for g in _spread(ordered_sequences)],
        "support_domain": [r["sequence_id"] for r in by_domain_rows],
        "recorded_support": [r["sequence_id"] for r in by_evidence],
    }


CR05_STRATEGIES = {
    "cr05_time": "time",
    "cr05_dimension": "dimension",
    "cr05_temporal_domain": "temporal_ranges",
    "cr05_spatial": "spatial",
    "cr05_common_root": "common_root",
    "cr05_endpoints": "endpoints",
    "cr05_combined": "combined",
}


def build_evidence_views(
    catalog_doc: dict | list,
    manifest_doc: dict,
    routes_doc: dict | None = None,
    *,
    view: str = "all",
    dimension: str | None = None,
    start_pts: int | None = None,
    end_pts: int | None = None,
    root: str | None = None,
    strategy: str | None = None,
) -> dict:
    """Project existing catalog, manifest, and relation routes into read-only retrieval views."""
    supported = (
        "all",
        "time",
        "dimension",
        "temporal_ranges",
        "spatial",
        "common_root",
        "endpoints",
        "combined",
        "evolution_orders",
    )
    if view not in supported:
        raise ValueError(f"Unsupported view {view!r}; expected one of {supported}")
    valid_strategies = (None, "default", "cr05", "cr05_evolution_orders", *CR05_STRATEGIES)
    if strategy not in valid_strategies:
        raise ValueError(f"Unsupported strategy {strategy!r}; expected one of {valid_strategies}")

    entries = _catalog_entries(catalog_doc)
    pool = list(manifest_doc.get("pool", ()))
    routes_doc = routes_doc or {}
    per_pts = routes_doc.get("per_pts", {})
    evolution = list(routes_doc.get("evolution", ()))
    domains_by_pts = routes_doc.get("domains_by_pts", {})

    def in_range(pts: int) -> bool:
        if start_pts is not None and pts < start_pts:
            return False
        if end_pts is not None and pts > end_pts:
            return False
        return True

    filtered_entries = [e for e in entries if in_range(int(e["pts"]))]
    time_pts = sorted({int(r["pts"]) for r in pool if in_range(int(r["pts"]))})

    by_dim: dict[str, list[dict]] = defaultdict(list)
    by_root: dict[str, list[dict]] = defaultdict(list)
    spatial_hits: list[dict] = []

    for row in filtered_entries:
        pts = int(row["pts"])
        for nom in row.get("nominations", ()):
            dim_id = nom.get("dimension_id")
            if dimension is not None and dim_id != dimension:
                continue
            item = {
                "pts": pts,
                "frame_id": row.get("frame_id"),
                "dimension": dim_id,
                "role": nom.get("role"),
                "applicable_region": nom.get("applicable_region"),
                "evidence_root_ids": list(nom.get("evidence_root_ids", ())),
            }
            by_dim[str(dim_id)].append(item)
            for eroot in nom.get("evidence_root_ids", ()):
                if root is None or eroot == root:
                    by_root[eroot].append(item)
            if nom.get("applicable_region") is not None:
                spatial_hits.append(item)

    temporal_ranges = []
    if len(filtered_entries) >= 2:
        pts_list = sorted({int(e["pts"]) for e in filtered_entries})
        for a, b in zip(pts_list, pts_list[1:]):
            temporal_ranges.append({"bounds_pts": [a, b], "endpoints_in_catalog": [a, b]})

    endpoints_view = []
    seen_routes = set()
    for pts_str, rlist in sorted(per_pts.items(), key=lambda kv: int(kv[0])):
        p = int(pts_str)
        if not in_range(p):
            continue
        for r in rlist:
            if root is not None and r.get("root") != root:
                continue
            ident = r.get("id")
            if ident is not None:
                if ident in seen_routes:
                    continue
                seen_routes.add(ident)
            endpoints_view.append(
                {
                    "pts": r.get("pts", [p]),
                    "channel": r.get("channel"),
                    "root": r.get("root"),
                    "source_frame_ids": r.get("source_frame_ids"),
                    "relation": r.get("measurement", {}).get("relation") or r.get("measurement", {}).get("change"),
                }
            )

    payload = {
        "source_sha256": manifest_doc.get("video_sha256"),
        "time_base": manifest_doc.get("time_base"),
        "image_cost": 0,
    }
    views = {
        "time": {"sampled_pts": time_pts, "catalog_pts": [int(e["pts"]) for e in filtered_entries]},
        "dimension": dict(sorted(by_dim.items())),
        "temporal_ranges": temporal_ranges,
        "spatial": {"nomination_regions": spatial_hits, "domains_by_pts": {p: rows for p, rows in domains_by_pts.items() if in_range(int(p))}},
        "common_root": dict(sorted(by_root.items())),
        "endpoints": endpoints_view,
        "evolution_orders": [
            {
                "id": ev.get("id"),
                "channel": ev.get("channel"),
                "pts": ev.get("pts"),
                "states": ev.get("states"),
                "roots": ev.get("roots"),
                "shared_point_counts": ev.get("shared_point_counts"),
            }
            for ev in evolution
            if (start_pts is None and end_pts is None or any(in_range(int(p)) for p in ev.get("pts", ()))
            and (root is None or root in ev.get("roots", ())))
        ],
    }
    views["combined"] = {
        "catalog_count": len(filtered_entries),
        "dimensions": {k: len(v) for k, v in views["dimension"].items()},
        "common_roots": len(views["common_root"]),
        "endpoint_routes": len(views["endpoints"]),
        "evolution_chains": len(views["evolution_orders"]),
    }
    extra: dict = {"strategy": strategy or "default"}
    if strategy is not None and strategy != "default":
        cr05_raw = _cr05_catalogue_views(catalog_doc, manifest_doc)
        if start_pts is not None or end_pts is not None:
            cr05_raw = {k: [p for p in v if in_range(p)] for k, v in cr05_raw.items()}
        cr05_evol = _cr05_evolution_orders(evolution, routes_doc)
        if strategy == "cr05":
            extra["cr05_orders"] = cr05_raw
            if evolution:
                extra["cr05_evolution_orders"] = cr05_evol
        elif strategy == "cr05_evolution_orders":
            extra["cr05_evolution_orders"] = cr05_evol
        else:
            extra["ordered_pts"] = cr05_raw[CR05_STRATEGIES[strategy]]

    if view == "all":
        return payload | extra | {"views": views}
    return payload | extra | {"view": view, "data": views[view]}
