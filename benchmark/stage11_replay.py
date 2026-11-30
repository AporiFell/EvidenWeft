"""Read saved Stage 11 originals for detailed component and M5 projection receipts."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from stage11 import digest, paired_endpoints, quality, read, write
from partial_modules_stage1.study import box_distance


def replay(case_dir, assessment):
    began = perf_counter()
    prediction = read(case_dir / "prediction.json")
    saved = read(case_dir / "frame_receipts.json")
    frames = []
    for row in saved:
        original = case_dir / row["png"]
        assert digest(original) == row["png_sha256"]
        with Image.open(original) as image:
            rgb = np.asarray(image.convert("RGB").resize(row["analysis_size"], Image.Resampling.BILINEAR))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        frames.append(row | {"rgb": image, "gray": gray, "t": row["seconds"], **quality(gray)})
    added, traces = paired_endpoints(frames, {"sha256":prediction["source_sha256"]}, audit_regions=True)
    with gzip.open(case_dir / "pair_scope.json.gz", "rt", encoding="utf-8") as source:
        assert [{k:v for k,v in row.items() if k!="component_audit"} for row in traces] == json.load(source)
    with gzip.open(case_dir / "research_catalogues.json.gz", "rt", encoding="utf-8") as source:
        catalogue = json.load(source)["D2_D3"]
    for dim, rows in added.items():
        assert sorted(
            json.dumps(r, sort_keys=True) for r in rows) == sorted(
            json.dumps(n, sort_keys=True) for rec in catalogue for n in rec["nominations"]
            if n["evidence_family"]=="stage11_registered_pair" and n["dimension_id"]==dim)
    roles = {}
    sw, sh = frames[0]["analysis_size"]
    nw, nh = frames[0]["native_size"]
    for role in assessment.get("roles", []):
        if not role.get("native_roi"):
            continue
        lo, hi = role["pts"]
        x,y,w,h = role["native_roi"]
        goal = [x*sw/nw,y*sh/nh,w*sw/nw,h*sh/nh]
        by_gate = Counter()
        for row in traces:
            p = row.get("target_pts")
            if p is None:
                if any(lo <= t <= hi for t in row["pts"]):
                    by_gate[row["state"]] += 1
                continue
            if not lo <= p <= hi:
                continue
            details = row["component_audit"]
            for raw in details["raw_components"]:
                if overlap(raw["bbox"], goal) < .20:
                    continue
                if raw["fate"] != "passed_component_formation":
                    by_gate[raw["fate"]] += 1
                    continue
                entry = next(r for r in details["local_candidates"] if r["bbox"]==raw["bbox"]
                             and r["pixels"]==raw["pixels"])
                if entry["blocks"]:
                    by_gate.update(entry["blocks"])
                elif entry["bbox"] not in details["retained_boxes"]:
                    by_gate["per_comparison_region_limit"] += 1
                else:
                    by_gate["retained_with_scoring_overlap"] += 1
        roles[role["id"]] = {"fate_counts_for_components_with_RoI_IOU_at_least_0_20": dict(by_gate)}

    projections = []
    for row in traces:
        if "comparison_root" not in row:
            continue
        for a,b in combinations(row["candidate_boxes"], 2):
            gap = box_distance(a,b)
            if gap > 0:
                projections.append({"pts":row["target_pts"], "comparison_root":row["comparison_root"],
                                    "source_roots":row["roots"], "analysis_size":[sw,sh],
                                    "residual_regions_xywh":[a,b], "rectangle_gap_analysis_px":gap})
    endpoints = defaultdict(list)
    for r in added["D3"]:
        endpoints[r["evidence_root_ids"][0]].append(r)
    paired_roots = {key for key, rows in endpoints.items() if len({r["sample"] for r in rows})==2}
    result = {"source_sha256":prediction["source_sha256"], "elapsed_s":perf_counter()-began,
              "verified_cached_originals":len(frames), "new_source_decodes":0,
              "proposals_equal_to_prediction":True, "roles":roles,
              "M5":{"single_source_plane_gaps":projections,
                    "common_edge_endpoint_counts_by_pair_root":
                        {k:dict(Counter(str(frames[r["sample"]]["pts"]) for r in endpoints[k]))
                         for k in sorted(paired_roots)},
                    "cross_time_comparable_object_relations":0,
                    "cross_time_status":"No rule establishes that the residuals or projected edge points are the same across the two endpoints.",
                    "physical_contact_or_cause":None}}
    return result, traces


def overlap(a,b):
    x,y,w,h = a
    u,v,s,t = b
    common = max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return common/max(1,w*h+s*t-common)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for key in ("cases", "prediction", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--select", nargs="+", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir()
    assessments = {c["name"]: c.get("assessment",{}) for c in read(args.cases)["cases"]}
    for name in args.select:
        summary, diagnostic = replay(args.prediction / name, assessments.get(name, {}))
        write(args.output / (name+".json"), summary)
        with gzip.open(args.output / (name+".json.gz"), "wt", encoding="utf-8") as handle:
            json.dump(diagnostic, handle, allow_nan=False)
        print(name, len(summary["M5"]["single_source_plane_gaps"]), flush=True)
