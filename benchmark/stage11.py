"""Paired endpoint and projected relation evaluation over the frozen media inventory."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from p1.core import quality
from dacf_research.prepare_inputs import digest, read, write
from evidenweft_phase1.source_review import timeline
from if16_research.nominate import nominate, paired_endpoints
from if16_research.select import group_roots
from if17_research.catalog import build_catalog
from run import score, originals

# Published source hashes from the unified media index. These exposures are development cases.
TRANSFER = {
    "sorting": "b5b0822a291cb4758396446fa1d7d7b3dace42eeff71ac81aa494b083bc4242f",
    "breakfast_arm": "9041fea3bf43a2e22daeedced4035ac7377a339e09243522329c98814b95d76b",
    "pin_gripper": "81cf36cf944b1c4efeaed706b2e8bc858b8f7b6f8153b242c8b340d412b7b243",
}


def source_for(asset):
    for alias in asset["local_aliases"]:
        path = Path(alias)
        if path.is_file() and digest(path) == asset["sha256"]:
            return path
    raise ValueError("No verified local copy for " + asset["id"])


def first_failure(assessor, original, clock, items, new_trace, outputs):
    catalogue = {f["pts"]: f["nominations"] for f in original["frames"]}
    records = {}
    for role in (assessor or {}).get("roles", ()):
        lo, hi = role["pts"]
        raw = [z["pts"] for z in clock if lo <= z["pts"] <= hi]
        coarse = [r["pts"] for r in items if lo <= r["pts"] <= hi]
        nomination = {p: sorted({n["dimension_id"] for n in catalogue[p]}) for p in coarse if p in catalogue}
        relevant_traces = [b for b in new_trace if any(lo <= p <= hi for p in b["pts"])]
        direct_status = Counter(b["state"] for b in relevant_traces)
        hirs = outputs.get("B0", {}).get("roi_support_pts", {}).get(role["id"], [])
        if not raw:
            cause = "no_exact_source_sample"
        elif not coarse:
            cause = "absent_from_FROZEN_coarse_pool"
        elif hirs:
            cause = "B0_local_support_present"
        elif not nomination:
            cause = "coarse_source_exists_but_not_in_B0_catalogue"
        else:
            cause = "B0_catalogue_address_exists_but_no_Roi_witness"
        records[role["id"]] = {
            "first_observed_gap_in_B0": cause, "source_pts_count":len(raw), "coarse_pts":coarse,
            "B0_catalogue_PTS_and_dimensions":nomination,"baseline_local_support_pts":hirs,
            "direct_pair_diagnostics_for_endpoints":dict(direct_status),
            "new_D2_roi_support":outputs.get("D2",{}).get("roi_support_pts",{}).get(role["id"],[]),
            "new_D3_roi_support":outputs.get("D3",{}).get("roi_support_pts",{}).get(role["id"],[]),
            "explicit_source_address_eligible":bool(raw), "agent_images_not_inferred_from_inventory":True,
        }
    return records


def using(frames, first, additions):
    by_pts = {row["pts"]: list(row["nominations"]) for row in first}
    for row in additions:
        p = frames[row["sample"]]["pts"]
        by_pts.setdefault(p, []).append(row)
    return [{"pts": p, "nominations": records} for p, records in sorted(by_pts.items())]


def analyse(case, source, benchmark, out, frozen_clock):
    start = perf_counter()
    out.mkdir()
    info, clock = timeline(source)
    fixed = benchmark is not None
    if fixed:
        manifest, base = (read(benchmark / "index" / name) for name in ("manifest.json", "catalog.json"))
        assert manifest["video_sha256"] == case["sha256"]
        needed = {r["source_frame"] for r in manifest["pool"]}
        assert all(clock[r["source_frame"]]["pts"] == r["pts"] for r in manifest["pool"])
    else:
        needed = set()
        last = float("-inf")
        for row in clock:
            if row["seconds"] - last >= .20 - 1e-7:
                needed.add(row["frame"])
                last = row["seconds"]
    native_width, native_height = info["width"], info["height"]
    shape = [320, max(8, round(native_height * 320 / native_width))]
    chosen = []
    for r in clock:
        if r["frame"] in needed:
            frame_id = f'{case["sha256"]}:{r["frame"]}:{r["pts"]}:{info["time_base"]}'
            chosen.append(r | {"frame_id": frame_id, "source_frame": r["frame"]})
    native, rasters = originals(source,
                                {"probe": {"size": [native_width, native_height], "time_base":info["time_base"]}},
                                chosen, frozen_clock, out)
    scaled = []
    frames = []
    for address, receipt in zip(chosen, native, strict=True):
        assert address["pts"] == receipt["pts"] and address["frame_id"] == receipt["frame_id"]
        with Image.open(out/receipt["png"]) as full:
            rgb = np.asarray(full.convert("RGB").resize(shape,Image.Resampling.BILINEAR))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        r = address | receipt | {"analysis_size":shape, "id":address["frame_id"]}
        frames.append(r)
        scaled.append(r | {"rgb": image, "gray": gray, "t": r["seconds"], "source_frame": r["frame"], **quality(gray)})
    write(out/"frame_receipts.json",frames)
    decode = perf_counter() - start
    time = perf_counter()
    if not fixed:
        old, _, _ = nominate(scaled, case)
        base = {"frames": using(scaled, [], [r for reasons in old.values() for r in reasons])}
    additions, receipts = paired_endpoints(scaled, case)
    d2, no_d2_trace = paired_endpoints(scaled, case, enabled=("D3",))
    assert d2["D3"] == additions["D3"] and not d2["D2"] and no_d2_trace == receipts
    variants = {"B0": base["frames"], "D2": using(scaled, base["frames"], additions["D2"]),
                "D3": using(scaled, base["frames"], additions["D3"]),
                "D2_D3": using(scaled, base["frames"], additions["D2"]+additions["D3"])}
    for option, body in variants.items():
        lookup = {f["pts"]: f["nominations"] for f in body}
        assert all(all(r in lookup[v["pts"]] for r in v["nominations"]) for v in base["frames"]), option
    output_dir = out / "combined-index"
    output_dir.mkdir()
    by_pts = {z["pts"]: z for z in scaled}
    original_images = {}
    library = []
    native_width, native_height = scaled[0]["native_size"]
    source_contract = case | {"path": str(source), "time_base": info["time_base"],
                              "probe": {"width": native_width, "height": native_height}}
    for sample in variants["D2_D3"]:
        row = by_pts[sample["pts"]]
        why = sample["nominations"]
        original_images[row["id"]] = {"path": str((out / row["png"]).resolve()), "sha256": row["png_sha256"],
                                      "pts": row["pts"], "type": "native_source_png"}
        library.append(sample | {"frame_id": row["id"], "source_frame": row["source_frame"],
                                 "t": row["t"], "time_base": row["time_base"], "video_sha256":case["sha256"],
                                 "image_dimensions": sorted({n["dimension_id"] for n in why}),
                                 "nomination_count": len(why), "independent_evidence_groups": group_roots(why)})
    indexed = build_catalog(library, source_contract, original_images, output_dir)
    assert {z["pts"]: z["nominations"] for z in indexed} == {z["pts"]: z["nominations"] for z in variants["D2_D3"]}
    # Archive original measurements before the separately supplied assessment is consulted.
    for path, packet in (("pair_scope", receipts), ("research_catalogues",variants)):
        with gzip.open(out/(path+".json.gz"),"xt",encoding="utf8") as handle:
            json.dump(packet,handle,ensure_ascii=False,allow_nan=False)
    evidence={"source_sha256":case["sha256"],"b0_coarse_pool":fixed,"source_frames_read":len(clock),
              "actual_rasters_exported_in_source_scan":rasters,"cached_original_count":len(needed),
              "pairs":len(receipts),"original_geometry_cost_s":decode,
              "algorithm_and_ablation_cost_s":perf_counter()-time,"new_reasons":{k:len(v) for k,v in additions.items()},
              "D3_independent_when_D2_disabled":True}
    write(out/"prediction.json", evidence)
    return evidence


def evaluate(case, source, out):
    def gzip_json(path):
        with gzip.open(path,"rt",encoding="utf8") as handle:
            return json.load(handle)
    arms = gzip_json(out/"research_catalogues.json.gz")
    traces = gzip_json(out/"pair_scope.json.gz")
    spec = case.get("assessment")
    scores = {arm: score(case, rows) if spec else None for arm, rows in arms.items()}
    _, clock = timeline(source)
    pool = read(out/"frame_receipts.json")
    source_score = {key: val for key,val in scores.items() if val is not None}
    receipt = first_failure(spec, {"frames":arms["B0"]}, clock, pool, traces, source_score)
    result = {"evidence": read(out/"prediction.json"), "roles": scores, "local_gap_audit": receipt,
              "catalogue_PTS_count":{arm:len(rows) for arm,rows in arms.items()}}
    write(out/"evaluation.json", result)
    return result


def main(field, args):
    cv2.setNumThreads(1)
    vault = read(args.vault)
    data = read(args.cases)["cases"]
    known = {c["name"] for c in data}
    data += [{"name":name, "sha256":sha, "id":"ew-"+sha} for name,sha in TRANSFER.items()]
    if args.select:
        data = [r for r in data if r["name"] in args.select]
    if field=="predict":
        args.output.mkdir()
        write(args.output/"study-lock.json",{"vault_sha256":digest(args.vault),"case_sha256":digest(args.cases),
              "names":[r["name"] for r in data],"assessment_fields_are_never_sent_to_predictor":True})
    else:
        lock=read(args.output/"study-lock.json")
        assert digest(args.vault)==lock["vault_sha256"] and digest(args.cases)==lock["case_sha256"]
        assert [r["name"] for r in data]==lock["names"]
    results={}
    for c in data:
        name=c["name"]
        asset=vault["assets"][c["sha256"]]
        source=source_for(asset)
        if field=="predict":
            record={k:c[k] for k in ("id","sha256")}
            results[name]=analyse(record,source,args.benchmark/name if name in known else None,
                                  args.output/name,args.vault.parent/asset["probe"]["clock"])
        else:
            results[name]=evaluate(c,source,args.output/name)
        print(name,field,flush=True)
    write(args.output/(field+"-summary.json"),results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("predict","score"))
    for key in ("vault","benchmark","cases","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--select",nargs="+")
    opt=parser.parse_args()
    main(opt.stage,opt)
