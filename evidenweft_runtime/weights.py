"""Dynamic attribute weight statistics, disjoint-root calibration, and separated reference sampling."""

from collections import defaultdict
from statistics import mean
from typing import Iterable, Mapping

from .clock import pt_from_frame_id


def compose_three_valued(left: bool | None, right: bool | None, operator: str = "and") -> bool | None:
    """Strong Kleene three-valued logic composition over True, False, and None."""
    for val in (left, right):
        if val is not None and not isinstance(val, bool):
            raise ValueError(f"Expected bool or None, got {val!r}")
    if operator == "and":
        if left is False or right is False:
            return False
        if left is True and right is True:
            return True
        return None
    if operator == "or":
        if left is True or right is True:
            return True
        if left is False and right is False:
            return False
        return None
    raise ValueError(f"Unknown logical operator: {operator}")


def compute_attribute_weight(
    item_ids: Iterable[object],
    values: Mapping[object, bool | None],
    *,
    theory: bool | None = None,
    scope: object = None,
    source: str | None = None,
    refs: Iterable[str] = (),
) -> dict:
    """Summarize deduplicated three-valued observations without fabricating 0.0 when n == 0."""
    deduped = list(dict.fromkeys(item_ids))
    passed = 0
    failed = 0
    unknown = 0
    for item_id in deduped:
        val = values[item_id]
        if val is True:
            passed += 1
        elif val is False:
            failed += 1
        elif val is None:
            unknown += 1
        else:
            raise ValueError(f"Expected True, False, or None for {item_id!r}, got {val!r}")
    n = passed + failed + unknown
    if n == 0:
        weight = None
        interval = None
    else:
        weight = passed / n
        interval = [passed / n, (passed + unknown) / n]
    payload = {
        "n": n,
        "pass": passed,
        "fail": failed,
        "unknown": unknown,
        "weight": weight,
        "interval": interval,
    }
    if theory is not None:
        payload["theory"] = theory
    if scope is not None:
        payload["scope"] = scope
    if source is not None:
        payload["source"] = source
    refs_list = list(refs)
    if refs_list:
        payload["refs"] = refs_list
    return payload


def calibration_support(native_rows: Mapping[int, dict], candidates: Iterable[int], *, dimension: str = "D2") -> tuple[set[int], set[str]]:
    """Collect all source PTS addresses and computation roots supporting candidate measurements."""
    pts_set = set(candidates)
    roots: set[str] = set()
    addresses = set(pts_set)
    for p in pts_set:
        prop = native_rows[p]["properties"][dimension]
        roots.update(prop.get("roots", ()))
        addresses.update(prop.get("compare_pts", ()))
    return addresses, roots


def disjoint_carrier_weights(
    native_rows: Mapping[int, dict],
    pools: Mapping[str, Iterable[int]],
    *,
    carriers: tuple[str, ...] = ("T", "D1", "D3", "D4", "D5", "D6"),
    target_dim: str = "D2",
) -> dict[str, dict]:
    """Compute 4-quarter embargoed disjoint-root dynamic weights for each candidate carrier."""
    clock = sorted(native_rows)
    if len(clock) < 4:
        return {}
    t_map = {p: float(native_rows[p]["clock"][1]) for p in clock}
    start, end = t_map[clock[0]], t_map[clock[-1]]
    span = max(end - start, 1e-9)
    block = {p: min(3, int((t_map[p] - start) * 4 / span)) for p in clock}
    truth = {p: native_rows[p]["properties"][target_dim]["value"] for p in clock}
    partitions = {q: [p for p in clock if block[p] == q] for q in range(4)}

    quarter_logs = {}
    for q, test in partitions.items():
        test_addr, test_roots = calibration_support(native_rows, test, dimension=target_dim)
        safe = []
        for p in clock:
            if block[p] % 2 == q % 2 or p in test_addr:
                continue
            prop = native_rows[p]["properties"][target_dim]
            if not (test_roots.intersection(prop["roots"]) or test_addr.intersection(prop["compare_pts"])):
                safe.append(p)
        entries = {}
        for d in carriers:
            carrier_set = set(pools.get(d, ()))
            distant = [p for p in safe if p in carrier_set]
            near = [p for p in distant if block[p] == (q ^ 1)]
            observed = [p for p in test if p in carrier_set]
            entries[d] = {
                "observed": compute_attribute_weight(observed, truth, scope={"quarter": q, "split": "observed"}),
                "video": compute_attribute_weight(
                    distant,
                    truth,
                    scope={"quarter": q, "split": "disjoint_video"},
                    refs=sorted({r for p in distant for r in native_rows[p]["properties"][target_dim]["roots"]}),
                ),
                "local": compute_attribute_weight(
                    near,
                    truth,
                    scope={"quarter": q, "split": "disjoint_local"},
                    refs=sorted({r for p in near for r in native_rows[p]["properties"][target_dim]["roots"]}),
                ),
            }
        quarter_logs[q] = {"test_pts": test, "eligible_calibration_pts": safe, "carriers": entries}
    return quarter_logs


def sample_references(
    native_rows: Mapping[int, dict],
    pools: Mapping[str, Iterable[int]],
    *,
    known_pts: Iterable[int] = (),
    dimension: str = "D2",
    max_centers: int = 2,
) -> dict:
    """Select separated before/after reference frames (where target_dim is False) around peak change centers."""
    clock = sorted(native_rows)
    if not clock:
        return {"change_centers": [], "references": [], "sequence": []}
    known_set = set(known_pts)
    t_map = {p: float(native_rows[p]["clock"][1]) for p in clock}
    values = {p: native_rows[p]["properties"][dimension]["value"] for p in clock}
    positive = [p for p in clock if values[p] is True]
    span = max(t_map[clock[-1]] - t_map[clock[0]], 1e-9)
    ranked = sorted(positive, key=lambda p: (-(native_rows[p]["properties"][dimension].get("strength") or 0.0), p))

    centers: list[int] = []
    for p in ranked:
        if p not in known_set and all(abs(t_map[p] - t_map[q]) >= span / 8 for q in centers):
            centers.append(p)
        if len(centers) == max_centers:
            break

    ref_inventories = [set(pools.get("D6", ())), set(pools.get("T", ())), set(clock)]
    references = []
    sequence: list[int] = []
    for idx, center in enumerate(centers):
        sequence.append(center)
        enough_before = max(t_map[clock[0]], t_map[center] - span / 4)
        enough_after = min(t_map[clock[-1]], t_map[center] + span / 4)
        sides = (("before", enough_before, t_map[center] - span / 16), ("after", t_map[center] + span / 16, enough_after))
        for side, lo, hi in sides:
            if idx > 0 and side == "before":
                continue
            candidates = {q for q in clock if lo <= t_map[q] <= hi and values[q] is False}
            inv = next((g & candidates for g in ref_inventories if (g & candidates)), set())
            if inv:
                chosen = min(inv, key=lambda q: (abs(t_map[q] - (lo + hi) / 2), q))
                references.append({"seed_pts": center, "direction": side, "pts": chosen})
                sequence.append(chosen)
    return {"change_centers": centers, "references": references, "sequence": list(dict.fromkeys(sequence))}


def rooted_pairs_from_nominations(nominations: Mapping[str, list[dict]], *, dimension: str = "D2") -> dict[str, dict]:
    """Group positive comparison nominations by exact evidence_root_id."""
    ordered: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    evidence: dict[str, list[dict]] = defaultdict(list)
    for row in nominations.get(dimension, ()):
        endpoints = tuple(sorted({pt_from_frame_id(fid) for fid in row.get("comparison_frame_ids", ())}))
        if len(endpoints) == 2:
            for root in row.get("evidence_root_ids", ()):
                ordered[root].add(endpoints)
                evidence[root].append(
                    {
                        "pts": pt_from_frame_id(row["frame_id"]),
                        "roi": row.get("applicable_region"),
                        "bbox_side": row.get("bbox_side"),
                    }
                )
    return {
        root: {"pts": list(next(iter(pts_set))), "regions": evidence[root]}
        for root, pts_set in ordered.items()
        if len(pts_set) == 1
    }
