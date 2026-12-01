"""Isolate historical first-batch selection from independent source-pixel evaluation."""
import argparse
from bisect import bisect_left
from collections import Counter
import gzip
import json
from math import floor, sqrt
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from stage11 import digest, read, write, REPO
from if16_research.select import display
from p14_scene_prototypes.features import histogram


HISTOGRAM = read(REPO/"p14_scene_prototypes/protocol.json")["histogram"]
DIMS = [f"D{i}" for i in range(1,7)]


def uniform(times,count):
    """Historical P2-18 uniformly spaced time targets with one nearest unused sample each."""
    n=min(count,len(times))
    if n==0:
        return []
    targets=np.linspace(times[0],times[-1],n) if n>1 else [(times[0]+times[-1])/2]
    selected=[]
    low=0
    for i,target in enumerate(targets):
        high=len(times)-n+i
        cut=bisect_left(times,target,low,high+1)
        picked=min({min(high,cut),max(low,cut-1)},key=lambda j:(abs(times[j]-target),j))
        selected.append(picked)
        low=picked+1
    return selected


def colour_trace(png_rows, folder):
    old=None
    values=[]
    for frame in png_rows:
        path=folder/frame["png"]
        if digest(path)!=frame["png_sha256"]:
            raise ValueError(f"PNG signature drift at {frame['pts']}")
        with Image.open(path) as raw:
            rgb=np.asarray(raw.convert("RGB").resize(tuple(frame["analysis_size"]),Image.Resampling.BILINEAR))
        current=histogram(rgb,HISTOGRAM)
        distance=0.0 if old is None else sqrt(max(0.0,1-min(1.0,float(np.sum(np.sqrt(old*current))))))
        values.append(distance)
        old=current
    return values


def basic_visual(differences,count):
    if count<2:
        return [len(differences)//2] if count and differences else []
    last=len(differences)-1
    high=sorted(range(1,last),key=lambda i:(-differences[i],i))
    return sorted({0,last,*high[:count-2]})


def multidim(png_rows, frame_rows,count):
    source_order={x["pts"]:i for i,x in enumerate(png_rows)}
    channels={d:[] for d in DIMS}
    frames=[]
    for row in frame_rows:
        sample=source_order[row["pts"]]
        frames.append({"sample":sample,"t":png_rows[sample]["seconds"]})
        for reason in row["nominations"]:
            channels[reason["dimension_id"]].append(reason|{"sample":sample})
    indices, allocation=display(png_rows,frames,channels,budget=count)
    return indices,allocation


def read_arms(base):
    with gzip.open(base/"arms.json.gz","rt",encoding="utf-8") as handle:
        return json.load(handle)


def predict(pool_dir,arm_dir):
    start=perf_counter()
    frames=read(pool_dir/"frame_receipts.json")
    catalogue=read_arms(arm_dir)
    source=read(pool_dir/"prediction.json")["source_sha256"]
    times=[r["seconds"] for r in frames]
    assert times==sorted(set(times))
    colours=colour_trace(frames,pool_dir)
    n=min(8,len(catalogue["B0"]),len(catalogue["C"]),len(times))
    natural_n=min(len(times),max(2,floor(times[-1]-times[0])+1))
    pts=[r["pts"] for r in frames]
    indices_b0, _=multidim(frames,catalogue["B0"],n)
    indices_c, _=multidim(frames,catalogue["C"],n)
    equal=dict(U=uniform(times,n), V=basic_visual(colours,n), B0=indices_b0, C=indices_c)
    assert all(len(set(v))==n for v in equal.values())
    equal={k:[pts[i] for i in v] for k,v in equal.items()}
    natural={k:[r["pts"] for r in catalogue[k]] for k in ("B0","A","B","C")}
    natural.update(U=[pts[i] for i in uniform(times,natural_n)],V=[pts[i] for i in basic_visual(colours,natural_n)])
    maps={r["pts"]:(r["png_sha256"],r["rgb_sha256"],r["source_frame"]) for r in frames}
    selected={p for z in (equal,natural) for values in z.values() for p in values}
    increments={}
    base=set(natural["B0"])
    for k in ("A","B","C"):
        per_pts={row["pts"]:row["nominations"] for row in catalogue[k] if row["pts"] not in base}
        increments[k]={p:{"roles":sorted({r["role"] for r in entries}),
                          "dimensions":sorted({r["dimension_id"] for r in entries}),
                          "roots":sorted({h for r in entries for h in r["evidence_root_ids"]})}
                       for p,entries in per_pts.items()}
    return {"source_sha256":source,"time_base":frames[0]["time_base"],"equal_count":n,"equal":equal,"natural":natural,
            "originals":{p:maps[p] for p in sorted(selected)},"comparison_seconds":perf_counter()-start,
            "actual_signed_pool_pngs_read":len(frames),"new_video_decodes":0,
            "historical_adjacent_colour":[[a,b,q] for a,b,q in zip(pts,pts[1:],colours[1:])],
            "new_catalogue_reasons":increments}


def has_chain(witness,chain):
    current=float("-inf")
    for role in chain:
        current=next((p for p in witness[role] if p>current),None)
        if current is None:
            return False
    return True


def score(pts, spec, time_base):
    assert spec["time_base"]==time_base
    witness={key:[p for p in pts if any(lo<=p<=hi for lo,hi in item["windows"])] for key,item in spec["roles"].items()}
    span={}
    for before,after in spec["brackets"]:
        possibilities=[(q-p,p,q) for q in witness[after] for p in witness[before] if p<q]
        span[before+" -> "+after]=min(possibilities) if possibilities else None
    return {"roles":sum(bool(v) for v in witness.values()),"denominator":len(witness),
            "kind_hits":dict(Counter(spec["roles"][k]["kind"] for k,v in witness.items() if v)),
            "chains":sum(has_chain(witness,c) for c in spec["chains"]),"chain_denominator":len(spec["chains"]),
            "hits":witness,"brackets_ticks_width_left_right":span}


def match(pred,spec):
    base=set(pred["natural"]["B0"])
    increments={}
    for arm,entries in pred["new_catalogue_reasons"].items():
        added=sorted(map(int,entries))
        fresh=score(added,spec,pred["time_base"])
        common=score(sorted(base),spec,pred["time_base"])
        gains=[role for role,pts in fresh["hits"].items() if pts and not common["hits"][role]]
        richer=sorted(role for role,pts in fresh["hits"].items() if pts and common["hits"][role])
        unknown=sorted(set(added)-{p for role in fresh["hits"].values() for p in role})
        increments[arm]={"fresh_role_names":gains,"additional_samples_within_known_roles":richer,
                         "new_address_count":len(added),"not_individually_labelled_pts":unknown,
                         "added_witness_pts":fresh["hits"]}
    return {"partition":spec["partition"],"time_base":pred["time_base"],
            "equal":{k:score(v,spec,pred["time_base"]) for k,v in pred["equal"].items()},
            "natural":{k:score(v,spec,pred["time_base"]) for k,v in pred["natural"].items()},
            "incremental":increments}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    actions=parser.add_subparsers(dest="mode",required=True)
    plan=actions.add_parser("predict")
    for k in ("pool","arms","out"):
        plan.add_argument("--"+k,type=Path,required=True)
    plan.add_argument("--select",nargs="*")
    evaluate=actions.add_parser("score")
    for k in ("predictions","rubric","lock","out"):
        evaluate.add_argument("--"+k,type=Path,required=True)
    args=parser.parse_args()
    if args.mode=="predict":
        cv2.setNumThreads(1)
        args.out.mkdir()
        for path in sorted(args.arms.iterdir()):
            if (path/"arms.json.gz").exists() and (not args.select or path.name in args.select):
                write(args.out/(path.name+".json"),predict(args.pool/path.name,path))
                print(path.name,flush=True)
    else:
        seal=read(args.lock)
        assert digest(args.rubric)==seal["files"][args.rubric.name]
        result={}
        specs=read(args.rubric)
        for folder in args.predictions.iterdir():
            if folder.suffix==".json" and folder.stem in specs:
                result[folder.stem]=match(read(folder),specs[folder.stem])
        write(args.out,result)
