"""Selection-only experiment. Prediction receives signed coarse inputs, never the rubric."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from stage11 import digest, read, write
from stage13 import basic_visual, colour_trace, multidim, read_arms, score, uniform

COUNTS = (4, 8, 12, 16, 24, 32, 48, 64)


def bundles(catalogue):
    by_id = {n["frame_id"]: row["pts"] for row in catalogue for n in row["nominations"]}
    supported = defaultdict(lambda: defaultdict(set))
    reasons = defaultdict(set)
    for row in catalogue:
        for reason in row["nominations"]:
            dimension = reason["dimension_id"]
            for root in reason["evidence_root_ids"]:
                reasons[row["pts"]].add(root)
                if dimension in {"D2", "D3"}:
                    endpoints = tuple(sorted({by_id[f] for f in reason["comparison_frame_ids"] if f in by_id}))
                    if len(endpoints) == 2 and row["pts"] in endpoints:
                        supported[root][endpoints].add((row["pts"], dimension))
    valid = {}
    for root, pairs in supported.items():
        if len(pairs) != 1:
            continue
        endpoints, support = next(iter(pairs.items()))
        if {p for p, _ in support} == set(endpoints) and {d for _, d in support} == {"D2", "D3"}:
            valid[root] = endpoints
    return valid, reasons


def complement(pool, catalogue, count, historical, index):
    """One explicit pair opportunity after endpoint anchors. Historical fill remains available."""
    opportunities, roots = index
    pts_in_pool = [r["pts"] for r in pool]
    candidates = {r["pts"] for r in catalogue}
    ordered = list(historical)
    anchor = [p for p, meta in historical.items() if meta["allocation"] == "source range endpoint"]
    selected = set(anchor)
    consumed = set().union(*(roots[p] for p in selected))
    used = None
    if count > len(selected):
        span = lambda pair: pair[1] - pair[0]
        depth = {p: min(abs(p-a) for a in anchor) if anchor else 0 for p in candidates}
        # Compare only evidence-eligible pairs. Timing breaks ties without comparing
        # D2 and D3 numeric strengths across different support representations.
        feasible = [(root, pair) for root, pair in opportunities.items()
                    if root not in consumed and 0 < len(set(pair)-selected) <= count-len(selected)]
        if feasible:
            root, pair = max(feasible, key=lambda entry: (
                min(depth[p] for p in entry[1] if p not in selected), span(entry[1]), -entry[1][0], entry[0]))
            selected.update(pair)
            used = {"root": root, "pts": list(pair)}
    for p in ordered:
        if len(selected) == count:
            break
        selected.add(p)
    assert len(selected) == count
    assert selected <= candidates and selected <= set(pts_in_pool)
    return sorted(selected), used


def reason_audit(catalogue, slots, pts):
    selected = set(slots)
    enhanced = [(r["pts"], n) for r in catalogue for n in r["nominations"] if n.get("measurement")]
    groups = defaultdict(set)
    for row in catalogue:
        for reason in row["nominations"]:
            for root in reason["evidence_root_ids"]:
                groups[row["pts"], root].add(reason["dimension_id"])
    return {"reasons": dict(Counter(n["dimension_id"] for r in catalogue for n in r["nominations"])),
            "measured_details": len(enhanced),
            "measured_details_at_selected_pts": sum(p in selected for p, n in enhanced),
            "new_details_won_slot": sum(bool(x["support"] and x["support"].get("measurement")) for x in slots.values()),
            "slots": {p: {"allocation": row["allocation"], "reason": row["support"] and {
                key: row["support"][key] for key in ("dimension_id", "role", "priority_within_dimension",
                                                  "comparison_frame_ids", "evidence_root_ids")}}
                for p, row in slots.items()},
            "frame_root_pairs_with_multiple_dimensions": sum(len(dimensions)>1 for dimensions in groups.values()),
            "source_pool_count": len(pts)}


def predict(pool_folder, arm_folder):
    began = perf_counter()
    pool = read(pool_folder/"frame_receipts.json")
    arms = read_arms(arm_folder)
    points = [r["pts"] for r in pool]
    times = [r["seconds"] for r in pool]
    distances = colour_trace(pool, pool_folder)
    assert points == sorted(set(points)) and times == sorted(set(times))
    inventory = {label: [r["pts"] for r in arms[label]] for label in ("B0", "A", "B", "C")}
    index = bundles(arms["C"])
    curves, audits, pairs = {}, {}, {}
    for count in COUNTS:
        if count > min(len(pool), len(inventory["B0"]), len(inventory["C"])):
            continue
        views = {"U": [points[i] for i in uniform(times, count)],
                 "V": [points[i] for i in basic_visual(distances, count)]}
        for arm in ("B0", "C"):
            indices, allocation = multidim(pool, arms[arm], count)
            views[arm] = [points[i] for i in indices]
            slots = {points[i]: row for i, row in allocation.items()}
            if count == 8:
                audits[arm] = reason_audit(arms[arm], slots, points)
        views["P"], pairs[count] = complement(pool, arms["C"], count, slots, index)
        assert all(len(set(v)) == count for v in views.values())
        curves[count] = views
    for arm in ("B0", "C"):
        n = len(inventory[arm])
        inventory[f"U_at_{arm}"] = [points[i] for i in uniform(times, n)]
        inventory[f"V_at_{arm}"] = [points[i] for i in basic_visual(distances, n)]
        assert len(inventory[f"U_at_{arm}"]) == len(inventory[f"V_at_{arm}"]) == n
    return {"curves": curves, "historical_eight_audit": audits, "matched_natural": inventory,
            "explicit_pair_count": len(index[0]), "used_pair_by_count": pairs,
            "time_base": pool[0]["time_base"], "coarse_pts": points,
            "source_sha256": read(pool_folder/"prediction.json")["source_sha256"],
            "analysis_png_signature_checks": len(pool), "comparison_seconds": perf_counter()-began}


def role_bound(witnesses, budget):
    frame_masks = defaultdict(int)
    for i, points in enumerate(witnesses.values()):
        for p in points:
            frame_masks[p] |= 1 << i
    fewest = {0: 0}
    for cover in set(frame_masks.values()):
        for old, cost in list(fewest.items()):
            union = old | cover
            fewest[union] = min(fewest.get(union, budget+1), cost+1)
    return max(mask.bit_count() for mask, cost in fewest.items() if cost <= budget)


def evaluate(pred, spec):
    def assess(points):
        row = score(points, spec, pred["time_base"])
        row["verified_bracket_seconds"] = {k: float(Fraction(pred["time_base"])*v[0]) if v else None
                                           for k, v in row["brackets_ticks_width_left_right"].items()}
        known = {p for v in row["hits"].values() for p in v}
        row["extra_address_witnesses_within_scored_roles"] = len(known) - role_bound(row["hits"], len(known))
        row["unlabelled_pts"] = sorted(set(points)-known)
        return row
    natural = {k: assess(v) for k, v in pred["matched_natural"].items()}
    pool = assess(pred["coarse_pts"])
    curves = {}
    for n, arms in pred["curves"].items():
        curves[n] = {k: assess(v) for k, v in arms.items()}
        curves[n]["admitted_role_upper_bound"] = {k: role_bound(natural[k]["hits"], int(n)) for k in ("B0", "C")}
        curves[n]["admitted_role_upper_bound"]["coarse"] = role_bound(pool["hits"], int(n))
    return {"coarse": pool, "inventory": natural, "curves": curves, "original_partition": spec["partition"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="action", required=True)
    select = commands.add_parser("predict")
    for name in ("pool", "arms", "output"):
        select.add_argument("--"+name, type=Path, required=True)
    assess = commands.add_parser("score")
    for name in ("predictions", "rubric", "lock", "output"):
        assess.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    if args.action == "predict":
        args.output.mkdir()
        for folder in sorted(args.arms.iterdir()):
            if folder.is_dir() and (folder/"arms.json.gz").exists():
                write(args.output/(folder.name+".json"), predict(args.pool/folder.name, folder))
                print(folder.name, flush=True)
    else:
        lock = read(args.lock)
        assert digest(args.rubric) == lock["files"][args.rubric.name]
        rubric = read(args.rubric)
        write(args.output, {f.stem: evaluate(read(f), rubric[f.stem]) for f in args.predictions.glob("*.json")
                            if f.stem in rubric})
