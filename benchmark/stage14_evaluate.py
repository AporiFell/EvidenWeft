"""Join sealed Stage 13 observations only after Stage 14 has produced its addresses."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from inventory import sha, write
from run import read
from stage13 import multidim, score


def scans(args, rubric):
    cases, totals = {}, Counter()
    expected = read(args.stage/"cases-fixed.json") | read(args.stage/"cases-historical-holdouts.json")
    for folder in args.scans:
        for case in sorted(folder.iterdir()):
            if not (case/"D/receipt.json").exists():
                continue
            name = case.name
            if name in cases:
                raise ValueError(f"Ambiguous full-frame run for {name}")
            base = read(case/"base_scan.json")
            clock = read(case/"clock.json")
            exact = [r["pts"] for r in clock["frames"]]
            assert [r["pts"] for r in base["frames"]] == exact
            assert clock["source_sha256"] == expected[name]
            spec = rubric.get(name)
            frozen_cases = args.prior/("B0" if name not in {"h01", "h02"} else "B0-holdout")
            before = read(frozen_cases/name/"index/catalog.json")["frames"]
            assessed = {}
            for arm in ("A","B","C","D","T"):
                summary = read(case/arm/"receipt.json")
                pool = summary["pool"]
                pts = [r["pts"] for r in pool]
                assert summary["source_sha256"] == expected[name]
                assert summary["raster_count"] == len(pts) == len(summary["measurements"])
                assert [r["pts"] for r in summary["measurements"]] == pts
                assert all(exact[row["source_frame"]] == row["pts"] for row in pool)
                if arm in {"C","T"}:
                    assert pts == exact
                rows = read(case/arm/"catalog.json")["frames"]
                assert set(summary["catalogue_pts"]) <= set(pts)
                if arm == "A":
                    def shape(subset):
                        return [(r["pts"], r["frame_id"], r["nominations"],r["independent_evidence_groups"]) for r in subset]
                    if shape(rows) != shape(before):
                        raise ValueError(f"Frozen 5 FPS differences at {name}")
                    totals["unchanged_A_catalogues"] += 1
                vals = {k:summary[k] for k in ("raster_count","counts","span_seconds","dimensions","seconds",
                                               "process_peak_working_set_bytes")}
                vals["natural_catalogue_size"] = len(rows)
                vals["time_base"] = summary["time_base"]
                assessed[arm] = vals
                if spec:
                    vals["pool"] = score(pts,spec,summary["time_base"])
                    vals["natural"] = score(summary["catalogue_pts"],spec,summary["time_base"])
            if spec:
                n = min(8, *(r["natural_catalogue_size"] for r in assessed.values()))
                for arm in assessed:
                    summary = read(case/arm/"receipt.json")
                    rows = read(case/arm/"catalog.json")["frames"]
                    pool = [r | {"seconds":r["t"]} for r in summary["pool"]]
                    indices, _ = multidim(pool,rows,n)
                    assessed[arm]["equal"] = score(sorted(pool[i]["pts"] for i in indices),spec,summary["time_base"])
                if name == "reel":
                    exact_role = next(k for k,v in spec["roles"].items() if v["kind"]=="short_transition")
                    target = spec["roles"][exact_role]["windows"][0][0]
                    for arm in assessed:
                        summary = read(case/arm/"receipt.json")
                        rows = read(case/arm/"catalog.json")["frames"]
                        assessed[arm]["short_event"] = {
                            "measured":[r for r in summary["measurements"] if r["pts"] == target],
                            "nominated_as":[n for r in rows if r["pts"] == target for n in r["nominations"]]}
            cases[name] = {"source_sha256":expected[name],"native_count":len(exact),"arms":assessed,
                           "cue_edges":sum(bool(r["cues"]) for r in base["edges"]),
                           "cue_ranges":len(base["investigation_ranges"]),"base_scan_seconds":base["seconds"]}
            if name == "reel":
                cases[name]["flash_edges"] = [r for r in base["edges"] if target in r["pts"]]
                cases[name]["flash_ranges"] = [r["bounds_pts"] for r in base["investigation_ranges"]
                                               if r["bounds_pts"][0] < target < r["bounds_pts"][1]]
    assert set(cases) == set(expected)
    return {"cases":cases,"b0_equivalent":totals["unchanged_A_catalogues"],
            "native_count":sum(r["native_count"] for r in cases.values())}


def main(args):
    lock = read(args.prior/"evaluation-lock.json")
    rubric_file = args.prior/"fine-rubric.json"
    assert sha(rubric_file) == lock["files"][rubric_file.name]
    rubric = {k:v for k,v in read(rubric_file).items() if isinstance(v,dict) and "roles" in v}
    assert set(rubric) == {"h01","h02","robot","pour","led","reel"}
    output = scans(args, rubric)
    write(args.stage/"density-summary.json", output)
    records = {}
    audit = {}
    for data_path in args.selections:
        score_path = args.stage/(data_path.name+"-score.json")
        records.update(read(score_path))
        stage13 = args.prior/("prediction" if data_path.name.endswith("fixed") else "holdout-prediction-complete")
        for p in data_path.glob("*.json"):
            current, old = read(p),read(stage13/p.name)
            if "8" in current["curves"]:
                assert all(current["curves"]["8"][k]==pts for k,pts in old["equal"].items())
                audit[p.stem] = {**current["historical_eight_audit"], "count_pairs":current["explicit_pair_count"],
                                "pair8":current["used_pair_by_count"]["8"],
                                "same_addresses":current["curves"]["8"]["B0"]==current["curves"]["8"]["C"],
                                "inventory":{k:len(v) for k,v in current["matched_natural"].items()}}
    write(args.stage/"selector-audit.json", audit)
    fields = ("case","count","arm","roles","denominator","chains","chain_denominator",
              "competition_witnesses","brackets","median_bracket_seconds","repeated_role_addresses")
    from statistics import median
    with (args.stage/"coverage-curves.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, r in sorted(records.items()):
            for count, arms in list(r["curves"].items())+[("natural",r["inventory"])]:
                for arm, result in arms.items():
                    if "hits" not in result:
                        continue
                    widths = [v for v in result["verified_bracket_seconds"].values() if v is not None]
                    writer.writerow({"case":name,"count":count,"arm":arm,**{k:result[k] for k in fields[3:7]},
                        "competition_witnesses":sum(result["kind_hits"].get(k,0) for k in ("competing","counter","competition")),
                        "brackets":len(widths),"median_bracket_seconds":median(widths) if widths else None,
                        "repeated_role_addresses":result["extra_address_witnesses_within_scored_roles"]})


def replay_cumulative(stage, scans, historical):
    from importlib.util import module_from_spec, spec_from_file_location
    assert sha(historical) == "ff914ebf705dc68552e664ac9cc9b491e56b3c2d62d3a23d4feba77aa65d9c1a"
    module = spec_from_file_location("dacf_stage3_frozen_sampling", historical)
    sampling = module_from_spec(module)
    module.loader.exec_module(sampling)
    output = {}
    for root in scans:
        for case in root.iterdir():
            if not (case/"D/receipt.json").is_file():
                continue
            evidence = read(case/"base_scan.json")
            clock = read(case/"clock.json")
            time = {r["pts"]:r["seconds"] for r in clock["frames"]}
            edges = {tuple(r["pts"]):r["raw_mad"] for r in evidence["edges"]}
            coordinates, links, total = sampling.cumulative(sorted(time), time, lambda a,b:edges.get((a,b)), .32)
            output[case.name] = {"source_sha256":clock["source_sha256"],"time_base":clock["stream"]["time_base"],
                "raw_path_total":total,"invalid_links":sum(not r["applicable"] for r in links),
                "zero_links":sum(r["state"]=="zero" for r in links),
                "investigation_spans":[{"bounds_pts":[a,b],"length_raw_path_MAD":sampling.delta(coordinates,a,b)}
                                       for a,b in (r["bounds_pts"] for r in evidence["investigation_ranges"])]}
    write(stage/"dacf-calculation.json", {"original_implementation_sha256":sha(historical),
          "maximum_applicable_gap_seconds":.32,"cases":output})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--prior",type=Path)
    cli.add_argument("--stage",type=Path,required=True)
    cli.add_argument("--scans",type=Path,required=True,nargs="+")
    cli.add_argument("--selections",type=Path,nargs="+")
    cli.add_argument("--dacf-cumulative",type=Path)
    args = cli.parse_args()
    if args.dacf_cumulative:
        replay_cumulative(args.stage,args.scans,args.dacf_cumulative)
    elif args.prior and args.selections:
        main(args)
    else:
        cli.error("supply --dacf-cumulative or both --prior and --selections")
