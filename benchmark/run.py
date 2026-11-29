"""Run B0 offline or compare a separately supplied runtime on the same source bytes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

from inventory import sha, write

HERE = Path(__file__).resolve().parent
DIMS = [f"D{i}" for i in range(1, 7)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def tree_identity(runtime):
    paths = [*runtime.glob("python/*.py"), *(runtime / "vendor/P2_24").rglob("*")]
    signed = {p.relative_to(runtime).as_posix():sha(p) for p in sorted(paths)
              if p.is_file() and "__pycache__" not in p.parts}
    return sha256(json.dumps(signed, sort_keys=True).encode()).hexdigest()


def originals(source, case, catalogue, clock_path, output):
    from PIL import Image
    w, h = case["probe"]["size"]
    with gzip.open(clock_path, "rt", encoding="utf-8") as handle:
        clock = json.load(handle)
    wanted = {r["source_frame"]:r for r in catalogue}
    if any(clock[i].get("best_effort_timestamp") != row["pts"] for i, row in wanted.items()):
        raise ValueError("index and native PTS clocks disagree")
    if not wanted:
        return [], 0
    folder = output / "originals"
    folder.mkdir(exist_ok=True)
    receipts = []
    command = ["ffmpeg","-v","error","-noautorotate","-threads","1","-i",str(source),
               "-map","0:v:0","-pix_fmt","rgb24","-fps_mode","passthrough","-f","rawvideo","-"]
    worker = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        for i in range(max(wanted)+1):
            rgb = worker.stdout.read(w*h*3)
            if len(rgb)!=w*h*3:
                raise ValueError("unexpected end of source PCM raster")
            if i not in wanted:
                continue
            row = wanted[i]
            out = folder / f"pts-{row['pts']}.png"
            Image.frombytes("RGB", (w,h), rgb).save(out)
            receipts.append({"pts":row["pts"],"frame_id":row["frame_id"],"native_size":[w,h],
                             "time_base":case["probe"]["time_base"],"rgb_sha256":sha256(rgb).hexdigest(),
                             "png_sha256":sha(out),"png":out.relative_to(output).as_posix()})
    finally:
        worker.stdout.close()
        worker.terminate()
        worker.wait(timeout=15)
    return receipts, max(wanted)+1


def score(case, library):
    native, analysis = (case["probe"]["size"], [320,round(case["probe"]["size"][1]*320/case["probe"]["size"][0])])
    def iou(a,b):
        x,y,w,h = a
        u,v,s,t = b
        overlap = max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
        return overlap/max(1,w*h+s*t-overlap)
    labels = case.get("assessment",{})
    roles = {}
    for role in labels.get("roles",[]):
        if not role.get("native_roi"):
            continue
        box = [p*analysis[i%2]/native[i%2] for i,p in enumerate(role["native_roi"])]
        roles[role["id"]] = [f["pts"] for f in library if role["pts"][0]<=f["pts"]<=role["pts"][1]
            and any(r["dimension_id"]!="D6" and r.get("applicable_region") and
                    iou(r["applicable_region"],box)>=.20 for r in f["nominations"])]
    chains = [x for x in labels.get("relations",[]) if all(t in roles for t in x)]
    def ordered(chain):
        last=float("-inf")
        for role in chain:
            last=next((p for p in roles[role] if p>last),None)
            if last is None:
                return False
        return True
    return {"roi_support_pts":roles,"roles_covered":sum(bool(p) for p in roles.values()),
            "roles_assessable":len(roles),"ordered_combos":sum(ordered(c) for c in chains),
            "combos_assessable":len(chains),"unannotated":"unknown"}


def run_case(case, args, vault, run_identity):
    if "nomination" not in args.modules:
        return {"name":case["name"],"source_sha256":case["sha256"],"state":"complete",
                "historical_P":case.get("historical_P"),"P_window":case.get("historical_P_window"),
                "historical_P_was_not_executed":True,"operations":None,"nominations":None,"score":None}
    signature = case["sha256"]
    raw = vault["assets"][signature]
    output = args.output / case["name"]
    output.mkdir(exist_ok=True)
    receipt = output / "result.json"
    if receipt.exists():
        value=read(receipt)
        if value["run_identity"]!=run_identity:
            raise ValueError("different run parameters; use a separate output")
        if value["state"]=="complete" and all(sha(output/p)==sig for p,sig in value["artifacts"].items()):
            return value
        raise ValueError("result is incomplete or altered; keep it and use a separate output")
    source = next(Path(p) for p in raw["local_aliases"] if Path(p).is_file() and sha(Path(p))==signature)
    start=time.perf_counter()
    indexed=output/"index"
    instrumentation=output/"operation_counts.json"
    attempt=time.time_ns()
    if not (indexed/"manifest.json").exists():
        if instrumentation.exists():
            raise ValueError("incomplete operation receipt after index failure")
        env=dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with (output/f"index-{attempt}.log").open("xb") as log:
            subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"measure_index.py"),
                            str(args.runtime/"python/index_video.py"),str(instrumentation),
                            "--video",str(source),"--out",str(indexed),"--fps","5","--window-seconds","30",
                            "--disable-dimensions",*args.disable],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    manifest=read(indexed/"manifest.json")
    assert manifest["video_sha256"]==signature and sorted(manifest["disabled_dimensions"])==sorted(args.disable)
    catalog=read(indexed/"catalog.json")["frames"]
    scoring=score(case,catalog) if "score" in args.modules else None
    native_path=output/"original_receipts.json"
    if "originals" in args.modules:
        if native_path.exists():
            native=read(native_path)
            assert all(sha(output/p["png"])==p["png_sha256"] for p in native["receipts"])
            assert {p["pts"] for p in native["receipts"]}=={r["pts"] for r in catalog}
        else:
            proof, count=originals(source,case,catalog,args.vault.parent/raw["probe"]["clock"],output)
            native={"receipts":proof,"actual_rasters_consumed":count}
            write(native_path,native)
    artifact_files=[indexed/"manifest.json",indexed/"catalog.json",indexed/"index.json",indexed/"wave.json"]
    if native_path.exists():
        artifact_files.extend([native_path,*(output/p["png"] for p in read(native_path)["receipts"])])
    if instrumentation.exists():
        artifact_files.append(instrumentation)
    result={"run_identity":run_identity,"state":"complete","name":case["name"],"source_sha256":signature,
            "pool":manifest["sampled_frame_count"],"nominations":manifest["nomination_counts"],
            "originals":len(read(native_path)["receipts"]) if native_path.exists() else None,
            "original_export_rasters_consumed":read(native_path)["actual_rasters_consumed"] if native_path.exists() else None,
            "index_declared_source_frames":manifest["source_frame_count"],"windows_reused":manifest["window_receipts_reused"],
            "operations":read(instrumentation) if instrumentation.exists() else None,"score":scoring,
            "historical_P":case.get("historical_P") if "historical" in args.modules else None,
            "P_window":case.get("historical_P_window") if "historical" in args.modules else None,
            "historical_P_was_not_executed":True,"seconds":time.perf_counter()-start,
            "peak_memory":read(instrumentation).get("indexer_own_peak_working_set_bytes") if instrumentation.exists() else None,
            "artifacts":{p.relative_to(output).as_posix():sha(p) for p in artifact_files}}
    write(receipt,result)
    return result


def main(args):
    random.seed(0)
    if "nomination" not in args.modules and set(args.modules)!={"historical"}:
        raise ValueError("original export and scoring require nomination")
    args.output=args.output.resolve()
    args.runtime=args.runtime.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    vault=read(args.vault)
    fixed=read(args.cases)
    lock=read(args.config)
    identity=tree_identity(args.runtime)
    if not args.candidate and identity!=lock["runtime_tree_sha256"]:
        raise ValueError("runtime byte identity does not match frozen B0")
    case_rows=fixed["cases"]
    if args.all_library:
        case_rows=list(case_rows)+[r|{"name":r["id"]} for r in vault["assets"].values()
                                   if r["sha256"] not in {c["sha256"] for c in case_rows}]
    if args.select:
        chosen=[r for r in case_rows if r["name"] in args.select or r["id"] in args.select]
        if len(chosen)!=len(set(args.select)):
            raise ValueError("unknown or repeated asset selection")
        case_rows=chosen
    run_identity={"runtime":identity,"protocol":sha(args.config),"cases":sha(args.cases),
                  "disable":sorted(args.disable),"modules":sorted(args.modules)}
    def execute(case):
        try:
            r=run_case(case,args,vault,run_identity)
        except (ValueError,KeyError,IndexError,StopIteration,OSError,subprocess.SubprocessError) as error:
            r={"name":case["name"],"state":"failed","error":str(error)}
        print(case["name"],r["state"],flush=True)
        return r
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        results=list(workers.map(execute,case_rows))
    prior={}
    if args.against:
        prior={r["name"]:r for r in read(args.against)["results"]}
    compare=[]
    for r in results:
        before=prior.get(r["name"])
        if before and r["state"]==before["state"]=="complete" and r["source_sha256"]==before["source_sha256"]:
            compare.append({"name":r["name"],"dimensions_before":before["nominations"],"dimensions_after":r["nominations"],
                            "score_before":before["score"],"score_after":r["score"]})
    write(args.output/f"summary-{time.time_ns()}.json",{"identity":run_identity,"results":results,"comparison":compare,
          "python":sys.version,"platform":platform.platform(),"paid_agent_calls":0})
    return not any(r["state"]=="failed" for r in results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for option in ("vault","cases","runtime","output"):
        parser.add_argument(f"--{option}",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=HERE/"B0.json")
    parser.add_argument("--against",type=Path)
    parser.add_argument("--select",nargs="+")
    parser.add_argument("--all-library",action="store_true")
    parser.add_argument("--candidate",action="store_true")
    parser.add_argument("--disable",nargs="*",choices=DIMS,default=[])
    parser.add_argument("--modules",nargs="+",choices=["nomination","originals","score","historical"],
                        default=["nomination","originals","score","historical"])
    parser.add_argument("--jobs",type=int,default=1)
    raise SystemExit(0 if main(parser.parse_args()) else 1)
