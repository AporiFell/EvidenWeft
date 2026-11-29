"""Link SHA-addressed local materials to prior labels and output a privacy-safe index."""
import argparse
import re
from pathlib import Path

from inventory import candidates, sha, write
from run import read


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for flag in ("root", "vault", "output", "public"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--lineage", type=Path)
    args = cli.parse_args()
    manifest = read(args.vault)
    known = manifest["assets"]
    for row in known.values():
        row.update(annotations=[], historical_receipts=[], known_failures=[])
        if row["probe"]["state"] != "readable":
            row["known_failures"].append("no_readable_video_stream")
        if row["probe"].get("clock"):
            row["probe"]["clock_sha256"] = sha(args.vault.parent/row["probe"]["clock"])
        if row.get("assessment"):
            row["annotations"].append({"kind":"frozen_native_pts","version":row["assessment_version"]})
    pattern = re.compile(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
    for path in candidates(args.root, "*.{json,md}"):
        lower = path.name.lower()
        if not any(key in lower for key in ("manifest","inventory","sealed","assess","sources","evaluation","protocol")):
            continue
        if {"cache","publish_data_060","publish_post_060","node_modules"} & set(path.parts):
            continue
        if not 0 < path.stat().st_size <= 2_000_000:
            continue
        data = path.read_bytes()
        refs = set(m.group().decode("ascii") for m in pattern.finditer(data)) & known.keys()
        for key in refs:
            record={"project_relative_path":path.relative_to(args.root).as_posix(),"sha256":sha(path)}
            known[key]["historical_receipts"].append(record)
            if any(needle in lower for needle in ("sealed","assess","evaluation")):
                known[key]["annotations"].append(record|{"kind":"matching_source_sha_in_historical_label_or_score_file"})
    if args.lineage:
        for relation in read(args.lineage):
            key=relation["asset_sha256"]
            if key not in known or any(p not in known for p in relation["parent_sha256"]):
                raise ValueError("lineage contains an unknown source")
            known[key]["lineage"]=relation
    write(args.output, manifest)
    public = []
    allowed = ("id","sha256","partition","exposure","may_publish_media","license","source_kind","capabilities","name")
    for row in known.values():
        item={k:row[k] for k in allowed if k in row}
        item["probe"]={k:v for k,v in row["probe"].items() if k not in ("clock",)}
        item["signed_history_link_count"]=len(row["historical_receipts"])
        item["annotations_available_locally"]=bool(row["annotations"])
        if isinstance(row["lineage"],dict):
            item["lineage"]={k:row["lineage"][k] for k in ("kind","parent_sha256","scope")}
        if row.get("source_metadata",{}).get("page"):
            item["public_source"]=row["source_metadata"]
        public.append(item)
    write(args.public,{"version":manifest["version"],"assets":public,"holdout_state":manifest["holdout_status"]})
