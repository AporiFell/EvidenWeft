"""Study which kinds of spatial support are needed for a paired nomination."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from stage11 import paired_endpoints, quality, read, using, write
from if16_research.common import COMPONENTS, RULES
from if16_research.nominate import proposal
from measure_index import peak_working_set

LOCAL = RULES["local"]
MIN_PIXELS = COMPONENTS["min_component_pixels"]
DELTA = COMPONENTS["delta"]


def spans(mask):
    boundaries = np.diff(np.r_[0, mask.astype(np.int8).ravel(), 0])
    return [[int(a), int(b-a)] for a,b in zip(
        np.flatnonzero(boundaries==1), np.flatnonzero(boundaries==-1), strict=True)]


def cached_frames(directory):
    for row in read(directory/"frame_receipts.json"):
        path = directory/row["png"]
        assert sha256(path.read_bytes()).hexdigest()==row["png_sha256"]
        with Image.open(path) as photo:
            rgb = np.asarray(photo.convert("RGB").resize(row["analysis_size"],Image.Resampling.BILINEAR))
        image = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        yield row | {"rgb":image,"gray":gray,"t":row["seconds"],**quality(gray)}


class SpatialStudy:
    def __init__(self, frames):
        self.frames = frames
        self.arms = {k:[] for k in ("B","C","E")}
        self.operations = Counter()
        self.unknown = Counter()

    def edge(self, crop, aligned, valid):
        a = cv2.Canny(crop,48,124)>0
        b = cv2.Canny(np.uint8(np.clip(aligned[:,:,0]*255,0,255)),48,124)>0
        kernel = np.ones((3,3),np.uint8)
        shared = a & (cv2.dilate(np.uint8(b),kernel)>0) & valid
        changed = ((a & (cv2.dilate(np.uint8(b),kernel)==0)) |
                   (b & (cv2.dilate(np.uint8(a),kernel)==0))) & valid
        return shared,changed

    def __call__(self, i, j, target, root, parents, aligned, difference, valid):
        self.operations["paired_direction"] += 1
        row = self.frames[target]
        h,w = difference.shape
        shape = [w,h]
        transform = [row["native_size"][0]/w,row["native_size"][1]/h]
        measure_domain = {"grid_size":shape,"native_size":row["native_size"],
                          "native_scale_xy":transform,"coordinate_convention":"analysis pixel centers mapped to unrotated source",
                          "target_pts":row["pts"],"reference_pts":self.frames[j if target==i else i]["pts"],
                          "time_base":row["time_base"],"domain_kind":"phase_aligned_raster_overlap",
                          "fit_quality_scope":"whole frame translation passed existing response and displacement tests"}
        def publish(arm,dim,role,domain,strength,bbox=None):
            entry = proposal(dim,role,target,[root],"stage12_independent_measurement",parents,strength,bbox,
                             measurement=measure_domain|domain, physical_relation=None)
            entry["frame_id"] = row["frame_id"]
            self.arms[arm].append(entry)
        mask = (difference>=DELTA) & valid
        fraction = float(mask.mean())
        mean = float(difference[valid].mean())
        if mean>=DELTA:
            publish("E","D2","whole_valid_overlap_pair_contrast",
                    {"kind":"valid_overlap_mean_difference","overlap_pixels":int(valid.sum())},mean)
        if fraction>COMPONENTS["max_component_area_fraction"]:
            self.unknown["global_fraction_local_attribution_unsupported"] += 1
            return
        if not mask.any():
            self.unknown["no_threshold_pixels"] += 1
            return
        self.operations["component_label"] += 1
        n, ids, stats, centers = cv2.connectedComponentsWithStats(np.uint8(mask),8)
        components = [k for k in range(1,n) if stats[k,4]>=MIN_PIXELS]
        if not components:
            self.unknown["insufficient_component_pixels"] += 1
        shared,changed = self.edge(row["gray"],aligned,valid)
        self.operations["paired_edge_pass"] += 1
        yy,xx = np.nonzero(shared & ~mask)
        for k in components:
            x,y,rw,rh,count = map(int,stats[k])
            support = ids[y:y+rh,x:x+rw]==k
            strength = float(difference[y:y+rh,x:x+rw][support].mean())
            box = [x,y,rw,rh]
            pixel_region = {"kind":"connected_difference_pixel_support","pixels":count}
            publish("B","D2","measured_local_contrast_support",pixel_region,strength,box)
            self.arms["C"].append(self.arms["B"][-1] | {
                "applicable_region":None,
                "measurement":measure_domain|pixel_region|{"mask_offset_xy":[x,y],
                    "mask_size":[rw,rh],"mask_runs_row_major":spans(support)}})
            cx,cy = centers[k]
            near = ((xx<x-3)|(xx>=x+rw+3)|(yy<y-3)|(yy>=y+rh+3)) & (
                np.hypot(xx-cx, yy-cy)<=LOCAL["context_edge_distance_px"])
            if near.any():
                dists = np.hypot(xx[near]-cx,yy[near]-cy)
                at = int(dists.argmin())
                domain = {"kind":"common_edge_to_measured_support","support_origin_grid_xy":[cx,cy],
                          "edge_grid_xy":[int(xx[near][at]),int(yy[near][at])],"grid_distance_px":float(dists[at])}
                publish("B","D3","projected_support_to_common_edge",domain,strength,box)
                publish("C","D3","projected_support_to_common_edge",domain,strength)
        vanished_edges = changed & mask
        if int(vanished_edges.sum())>=MIN_PIXELS:
            publish("C","D2","paired_edge_change_support",
                    {"kind":"thresholded_edge_change_pixels","mask_runs_row_major":spans(vanished_edges),
                     "mask_size":shape,"mask_offset_xy":[0,0],"pixels":int(vanished_edges.sum())},mean)
        # Same projected edge support at matched positions. Registration and pixel overlap
        # establish the comparison scope; these points do not certify object correspondence.
        near_change = cv2.dilate(np.uint8(mask),np.ones((7,7),np.uint8))>0
        near_y,near_x = np.nonzero(shared & near_change & ~mask)
        if len(near_x)>=MIN_PIXELS:
            # Deterministic separated points, with a minimum two-axis span.
            bins = {}
            for px,py in zip(near_x,near_y,strict=True):
                bins.setdefault((int(px)//8,int(py)//8),[int(px),int(py)])
            pts = list(bins.values())
            if len(pts)>=3 and hypot(np.ptp(np.asarray(pts)[:,0]),np.ptp(np.asarray(pts)[:,1]))>=8:
                publish("C","D3","paired_context_point_support",
                        {"kind":"projected_point_group_near_change","points_grid_xy":pts,
                         "matched_edge_pixel_count":len(near_x)},mean)


def run(indir, outdir):
    started=perf_counter()
    frames=list(cached_frames(indir))
    case = read(indir/"prediction.json")
    with gzip.open(indir/"research_catalogues.json.gz","rt",encoding="utf-8") as f:
        prior=json.load(f)
    study=SpatialStudy(frames)
    start_measure=perf_counter()
    fixed, trace=paired_endpoints(frames,{"sha256":case["source_sha256"]},measure=study)
    with gzip.open(indir/"pair_scope.json.gz","rt",encoding="utf-8") as f:
        assert trace==json.load(f),"comparison was changed"
    a=[n for row in prior["D2_D3"] for n in row["nominations"] if n["evidence_family"]=="stage11_registered_pair"]
    key=lambda n:json.dumps(n,sort_keys=True)
    assert sorted(map(key,a))==sorted(map(key,fixed["D2"]+fixed["D3"]))
    arms={"B0":prior["B0"],"A":prior["D2_D3"]}
    arms.update({k:using(frames,prior["B0"],v) for k,v in study.arms.items()})
    outdir.mkdir()
    target=outdir/"arms.json.gz"
    with gzip.open(target,"wt",encoding="utf-8") as f:
        json.dump(arms,f,ensure_ascii=False,allow_nan=False)
    write(outdir/"result.json",{"source_sha256":case["source_sha256"],
          "frame_addresses":{k:len(v) for k,v in arms.items()},
          "reasons_by_arm":{k:dict(Counter(n["role"] for n in v)) for k,v in study.arms.items()},
          "operations":dict(study.operations),"unknown":dict(study.unknown),
          "cached_verified_originals":len(frames),"source_decodes":0,
          "comparison_and_output_seconds":perf_counter()-start_measure,"elapsed_seconds":perf_counter()-started,
          "peak_python_working_set_bytes":peak_working_set(),"candidate_archive_bytes":target.stat().st_size})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--input",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--select",nargs="+",required=True)
    args=cli.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir()
    for name in args.select:
        run(args.input/name,args.output/name)
        print(name,flush=True)
