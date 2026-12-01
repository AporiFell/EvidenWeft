"""DACF midpoint sampling on real source gaps with an independent scan reference."""
import argparse
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from stage11 import read,write,digest,originals,timeline
from stage13 import uniform
from dacf_round3.acquire import Reader


def schedule(trace, clock):
    rows=[]
    ticks=sorted(clock)
    scale=next(iter(clock.values()))["seconds_per_tick"]
    for a,b,strength in trace:
        interior=[i for i in ticks if a<i<b]
        if interior:
            chosen=min(interior,key=lambda i:(abs(2*i-a-b),i))
            rows.append({"bounds_pts":[a,b],"target_pts":chosen,"interior_source_count":len(interior),
                         "endpoints_historical_hsv":strength,"duration_seconds":float((b-a)*scale)})
    ordered=sorted(rows,key=lambda z:(-z["endpoints_historical_hsv"],z["bounds_pts"][0]))
    return rows,ordered[:8],[rows[i] for i in uniform([v["bounds_pts"][0] for v in rows],8)]


def gray(path):
    with Image.open(path) as frame:
        return np.asarray(frame.convert("L").resize((320,180),Image.Resampling.BILINEAR),dtype=np.float32)/255


def measure(slot, path, parents, media):
    a,b=slot["bounds_pts"]
    left,right=[gray(parents/media[pts]["png"]) for pts in (a,b)]
    interior=gray(path)
    distances=[float(np.abs(u-v).mean()) for u,v in ((left,right),(left,interior),(interior,right))]
    return dict(endpoint_mad=distances[0], two_sided_mad=distances[1:],
                isolated_in_measured_triplet=min(distances[1:])>=.065 and distances[0]<.065,
                scope="Historical D5 contrast magnitude .065, not evidence of a scene cut")


def run(args):
    start=perf_counter()
    out=args.out
    out.mkdir()
    pred=read(args.predicted)
    assets=read(args.vault)["assets"]
    source=next(Path(x) for x in assets[pred["source_sha256"]]["local_aliases"] if Path(x).is_file()
                and digest(Path(x))==pred["source_sha256"])
    info,clock=timeline(source)
    indexed={r["pts"]:r|{"seconds_per_tick":Fraction(info["time_base"])} for r in clock}
    recovered,t1,t0=schedule(pred["historical_adjacent_colour"],indexed)
    # Output the full plan before any new source image is read.
    brackets={"salience":t1,"time_uniform":t0,"every_midpoint_reference":recovered}
    write(out/"schedule.json",brackets)
    files={r["pts"]:r for r in read(args.pool/"frame_receipts.json")}
    trials={}
    for arm,rows in (("T1",t1),("T0",t0)):
        reader=Reader(source,pred["source_sha256"],info,clock,out/arm)
        measurements=[]
        began=perf_counter()
        for slot in rows:
            try:
                receipt,_=reader.read(slot["target_pts"])
                outcome=measure(slot,Path(receipt["path"]),args.pool,files)
                measurements.append(slot | {"read_state":"verified","receipt":receipt,"measure":outcome})
            except ValueError as e:
                measurements.append(slot | {"read_state":"failed","detail":str(e),
                                              "decode_attempts":reader.failed.get(slot["target_pts"])})
        trials[arm]={"rows":measurements,"requested":len(rows),"verified":len(reader.receipts),
                     "seconds":perf_counter()-began,
                     "decoded_at_input_filter":sum(a["frames_at_input_filter"] or 0 for r in reader.receipts.values()
                                                  for a in r["decode_attempts"])}
    scan=out/"full-midpoint"
    scan.mkdir()
    frame_addresses=[{"source_frame":i["frame"],"pts":i["pts"],
                      "frame_id":f'{pred["source_sha256"]}:{i["frame"]}:{i["pts"]}:{info["time_base"]}'}
                     for i in (indexed[p["target_pts"]] for p in recovered)]
    native,raster_count=originals(source,{"probe":{"size":[info["width"],info["height"]],
                 "time_base":info["time_base"]}},frame_addresses,
                 args.vault.parent/assets[pred["source_sha256"]]["probe"]["clock"],scan)
    by_id={r["pts"]:r for r in native}
    trials["midpoint_scan_reference"]={"requested":len(recovered),"verified":len(native),"decoded_rasters":raster_count,
        "rows":[slot | {"read_state":"verified","receipt":by_id[slot["target_pts"]],
            "measure":measure(slot,scan/by_id[slot["target_pts"]]["png"],args.pool,files)} for slot in recovered]}
    # Keep true clock points and actual boundaries for the existing native AMR tool.
    pooled=sorted(files)
    nodes=[{"id":"timeline","kind":"source","children":[f"g{i}" for i in range(len(recovered))],
            "bounds_pts":[pooled[0],pooled[-1]],"start":indexed[pooled[0]]["seconds"],"end":indexed[pooled[-1]]["seconds"],
            "parent_id":None,"known_pts":pooled,"nominees":[],"stops":{}}]
    for i,slot in enumerate(recovered):
        a,b=slot["bounds_pts"]
        nodes.append({"id":f"g{i}","kind":"coarse_neighbor_gap","children":[],"bounds_pts":[a,b],
                      "start":indexed[a]["seconds"],"end":indexed[b]["seconds"],"parent_id":"timeline",
                      "known_pts":[a,b],"nominees":[],"stops":{}})
    write(out/"host-plan.json",{"sha256":pred["source_sha256"],"width":info["width"],"height":info["height"],
                "time_base":info["time_base"],"clock":clock,"nodes":nodes,"edges":[]})
    write(out/"result.json",{"source_sha256":pred["source_sha256"],"time_base":info["time_base"],
                             "trials":trials,"total_seconds":perf_counter()-start})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("predicted","pool","vault","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
