"""Inventory video assets without moving or publishing them."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import subprocess


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def candidates(root, glob):
    args = ["rg", "--files", "--hidden", "--no-ignore", "-g", glob]
    for directory in (".git", ".venv", "node_modules", "bwi01"):
        args.extend(["-g", f"!**/{directory}/**"])
    result = subprocess.run(args, cwd=root, capture_output=True, check=False)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return [root / p for p in result.stdout.decode("utf-8").splitlines()]


def probe(path, frames=False):
    args = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
            "-show_format", "-of", "json"]
    if frames:
        args.extend(["-show_frames", "-show_entries",
                     "frame=pts,best_effort_timestamp,duration:stream:format"])
    return json.loads(subprocess.check_output([*args, str(path)], stderr=subprocess.PIPE))


def audit(asset, paths, output):
    try:
        data = probe(paths[0], True)
        stream, = data["streams"]
        frames = data.get("frames", [])
        if not frames:
            raise ValueError("empty video stream")
        addresses = [r.get("best_effort_timestamp") for r in frames]
        clock = f"clocks/{asset}.json.gz"
        with gzip.open(output / clock, "xt", encoding="utf-8") as f:
            json.dump(frames, f)
        return {"state": "readable", "size": [stream["width"], stream["height"]],
                "fps": stream["avg_frame_rate"], "nominal_fps": stream["r_frame_rate"],
                "time_base": stream["time_base"], "duration_s": data["format"].get("duration"),
                "frames": len(frames), "first_pts": addresses[0], "last_pts": addresses[-1],
                "strictly_increasing": (None not in addresses and
                                        all(a < b for a, b in zip(addresses, addresses[1:]))),
                "clock": clock}
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
        return {"state": "unreadable", "error_type": type(error).__name__}


def main(args):
    top = args.output
    top.mkdir()
    (top / "clocks").mkdir()
    fixed = json.loads(args.fixed.read_text(encoding="utf-8"))
    records = {}
    entries = []
    for root in args.root:
        entries.extend(candidates(root, "*.{mp4,avi,mkv,mov,webm,ogv,m4v,mpeg,mpg,ts,nut,asf,wmv,flv,mts,m2ts,y4m}"))
    entries = sorted(set(p.resolve() for p in entries))
    with ThreadPoolExecutor(max_workers=6) as workers:
        for path, signature in zip(entries, workers.map(sha, entries), strict=True):
            records.setdefault(signature, []).append(path)
    summaries = {}
    selected = {}
    for entry in fixed["regression"]:
        original = args.root[0] / entry["path"]
        signature = sha(original)
        if signature in selected:
            raise ValueError(f"Duplicate regression source {entry['name']}")
        if signature not in records:
            raise ValueError(f"Uninventoried regression source {entry['name']}")
        selected[signature] = entry
    with ThreadPoolExecutor(max_workers=5) as workers:
        results = workers.map(lambda item: audit(item[0], item[1], top), records.items())
        for (signature, paths), data in zip(records.items(), results, strict=True):
            rule = selected.get(signature)
            summaries[signature] = {"id": f"ew-{signature}", "sha256": signature,
                "local_aliases": [str(p) for p in paths],
                "partition": "regression" if rule else "development",
                "exposure": "historical_seen_or_unverified", "may_publish_media": False,
                "license": "not_verified", "source_kind": "unknown", "lineage": "unknown_beyond_byte_aliases",
                "historical_contexts": sorted({next((str(p.relative_to(root).parts[0]) for root in args.root
                                                      if p.is_relative_to(root)), "unknown") for p in paths}),
                "probe": data, **({k:v for k,v in rule.items() if k!="path"} if rule else {})}
    write(top / "manifest.local.json", {"version": "bwi01-media-v1", "assets": summaries,
          "holdout": [], "holdout_status": "empty_pending_proven_unexposed_sources",
          "no_historical_data_reclassified_as_unseen": True})
    controls = []
    for signature, row in selected.items():
        probe_receipt = summaries[signature]["probe"]
        controls.append({k:v for k,v in row.items() if k!="path"} | {
            "id":f"ew-{signature}","sha256":signature,"probe":{k:v for k,v in probe_receipt.items() if k!="clock"}})
    write(top / "regression.json", {"media_version":"bwi01-media-v1","cases":controls})
    print(len(entries),len(records),len(controls), flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,action="append",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fixed",type=Path,required=True)
    main(parser.parse_args())
