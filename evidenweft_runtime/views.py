"""Read-only multi-view projections over catalog, manifest, and relation routes (zero image decoding)."""

from collections import defaultdict


def _catalog_entries(catalog_doc: dict | list) -> list[dict]:
    if isinstance(catalog_doc, list):
        return catalog_doc
    return list(catalog_doc.get("frames", catalog_doc.get("catalog", ())))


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
    if view == "all":
        return payload | {"views": views}
    return payload | {"view": view, "data": views[view]}
