"""Direct irregular-support comparison on existing A–E study inputs."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from measure_index import peak_working_set

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO/"video_observer_offline060"/"python"))
from local_observation import irregular_local_residual


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def image_cache(base):
    images = {}
    receipts = read(base/"frame_receipts.json")
    for r in receipts:
        path = base/r["png"]
        if sha256(path.read_bytes()).hexdigest() != r["png_sha256"]:
            raise ValueError(f"Frame receipt mismatch at PTS {r['pts']}")
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB").resize(tuple(r["analysis_size"]),Image.Resampling.BILINEAR))
        images[r["pts"]] = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    return images


def adequate(mask):
    # At least half of the smallest 4x4 subdivision's area, with two-dimensional support.
    height,width = mask.shape
    y,x = np.nonzero(mask)
    return (len(x)>=max(1,width*height/32) and x.max()-x.min()+1>=width/4
            and y.max()-y.min()+1>=height/4)


def from_records(rows,box,images):
    retained=[]
    for row in rows:
        a,b=row["pts"]
        part=irregular_local_residual(images[b],images[a],row,box)
        if part is not None:
            retained.append((row["root"],part))
    return retained[:2]


def quantify(sides, test):
    needed = [v for key in test for v in sides[key]]
    if any(len(sides[key])!=2 for key in test):
        return {"state":"insufficient_heldout_references"}
    mask=np.logical_and.reduce([v["valid_mask"] for _,v in needed])
    if not adequate(mask):
        return {"state":"insufficient_common_mask"}
    values=[round(float(v["difference"][mask].mean()),8) for _,v in needed]
    consistent=[value<=7 for value in values]
    contrast=[value>7 and value>v["background_mad"] for value,(_,v) in zip(values,needed)]
    keep=mask.reshape(-1).astype(np.int8)
    changes=np.diff(np.r_[0,keep,0])
    spans=[[int(a),int(b-a)] for a,b in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1),strict=True)]
    return {"state":"measured","source_roots":[p for p,_ in needed],"valid_pixels":int(mask.sum()),
            "mask_true_runs_row_major":spans,"average_8bit_absolute_difference":values,
            "consistent":consistent,"contrast":contrast}


def compare(base, previous):
    images=image_cache(base)
    a=read(previous/"A.json")
    with gzip.open(previous/"A-pairs.json.gz","rt",encoding="utf8") as f:
        pairs={r["root"]:r for r in json.load(f)}
    output=[]
    for job in a["rows"]:
        m=job["parent_measurement"]
        box=job["parent_box"]
        made={k:from_records([pairs[p] for p in m["by_side"][k]["roots"]],box,images) for k in ("a","b")}
        results={k:quantify(made,k) for k in ("a","b","ab")}
        joint=results["ab"]
        b_core=(joint["state"]=="measured" and all(joint["contrast"][:2]) and all(joint["consistent"][2:]))
        a_only=results["a"]["state"]=="measured" and all(results["a"]["contrast"])
        output.append({"pts":job["target_pts"],"box":box,"fits_reused":sum(len(x["roots"]) for x in m["by_side"].values()),
                       "domains":results,"b_core":b_core,"A_side_positive_difference":a_only,
                       "shared":joint["state"]=="measured" and all(joint["consistent"]),
                       "parent_label_unmodified":True})
    return {"rows":output,"new_geometric_fits":0,"new_source_decodes":0,
            "residual_reference_requests":sum(r["fits_reused"] for r in output),
            "cached_source_pngs_read":len(images),
            "A_local_positive_domains":sum(r["A_side_positive_difference"] for r in output),
            "B_core_domains":sum(r["b_core"] for r in output),"shared_domains":sum(r["shared"] for r in output),
            "status_by_scope":dict(Counter(f"{s}:{v['state']}" for r in output for s,v in r["domains"].items()))}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("originals","prior","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    start=perf_counter()
    result=compare(args.originals,args.prior)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result|{"seconds":perf_counter()-start,"peak_python_working_set_bytes":peak_working_set()},f,ensure_ascii=False)
