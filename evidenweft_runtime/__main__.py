"""CLI entrypoint for the EvidenWeft unified formal runtime."""

import argparse
import json
from pathlib import Path

from .capabilities import list_capabilities
from .clock import probe_source
from .dacf_amr import plan_dacf_gap, refine_amr_scope
from .indexing import index_full_source, low_level_scan
from .relations import RELATION_OPTIONS, compute_relations
from .resampling import resample_with_context
from .views import build_evidence_views


def main(argv=None):
    parser = argparse.ArgumentParser(prog="evidenweft_runtime")
    sub = parser.add_subparsers(dest="cmd", required=True)

    cap = sub.add_parser("capabilities")
    cap.add_argument("--status", choices=("stable", "experimental"))

    idx = sub.add_parser("index")
    idx.add_argument("--video", type=Path, required=True)
    idx.add_argument("--out", type=Path, required=True)
    idx.add_argument("--runtime", type=Path)
    idx.add_argument("--fps-mode", choices=("all_real_pts", "sampled"), default="all_real_pts")
    idx.add_argument("--sample-fps", type=float, default=5.0)
    idx.add_argument("--disable", nargs="*", default=[])

    rel = sub.add_parser("relations")
    rel.add_argument("--video", type=Path, required=True)
    rel.add_argument("--out", type=Path, required=True)
    rel.add_argument("--runtime", type=Path)
    rel.add_argument("--enabled", nargs="*", default=list(RELATION_OPTIONS))
    rel.add_argument("--scale", choices=("near", "scale"), default="scale")

    dacf = sub.add_parser("dacf")
    dacf.add_argument("--video", type=Path, required=True)
    dacf.add_argument("--manifest", type=Path, required=True)
    dacf.add_argument("--max-gap", type=float, default=0.32)

    amr = sub.add_parser("amr")
    amr.add_argument("--video", type=Path, required=True)
    amr.add_argument("--bounds", type=int, nargs=2, required=True)
    amr.add_argument("--roi", type=int, nargs=4)
    amr.add_argument("--level", choices=("time", "space", "nested"), default="time")
    amr.add_argument("--scope-id", default="amr-scope")

    res = sub.add_parser("resample")
    res.add_argument("--video", type=Path, required=True)
    res.add_argument("--runtime", type=Path)
    res.add_argument("--context-pts", type=int, nargs="*")
    res.add_argument("--bounds", type=int, nargs=2)
    res.add_argument("--source-dim")
    res.add_argument("--target-dim", default="D3")
    res.add_argument("--max-gap", type=float)

    vw = sub.add_parser("views")
    vw.add_argument("--out", type=Path, required=True)
    vw.add_argument("--view", default="all")
    vw.add_argument("--dimension")
    vw.add_argument("--start-pts", type=int)
    vw.add_argument("--end-pts", type=int)
    vw.add_argument("--root")

    args = parser.parse_args(argv)
    if args.cmd == "capabilities":
        print(json.dumps(list_capabilities(status=args.status), ensure_ascii=False, indent=2))
    elif args.cmd == "index":
        manifest = index_full_source(
            args.video,
            args.out,
            runtime_root=args.runtime,
            disabled_dimensions=args.disable,
            fps_mode=args.fps_mode,
            sample_fps=args.sample_fps,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.cmd == "relations":
        receipt = compute_relations(
            args.video,
            args.out,
            runtime_root=args.runtime,
            enabled=args.enabled,
            scale=args.scale,
        )
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
    elif args.cmd == "dacf":
        stream, clock = probe_source(args.video)
        scan_doc = low_level_scan(args.video, stream, clock)
        manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        print(json.dumps(plan_dacf_gap(manifest, scan_doc, max_gap=args.max_gap), ensure_ascii=False, indent=2))
    elif args.cmd == "amr":
        print(
            json.dumps(
                refine_amr_scope(args.video, args.bounds, roi=args.roi, scope_id=args.scope_id, level=args.level),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.cmd == "resample":
        result = resample_with_context(
            args.video,
            runtime_root=args.runtime,
            context_pts=args.context_pts,
            bounds_pts=tuple(args.bounds) if args.bounds else None,
            source_dimension=args.source_dim,
            target_dimension=args.target_dim,
            max_gap_s=args.max_gap,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.cmd == "views":
        cat = json.loads((args.out / "catalog.json").read_text(encoding="utf-8-sig"))
        man = json.loads((args.out / "manifest.json").read_text(encoding="utf-8-sig"))
        rt_file = args.out / "routes.json"
        routes = json.loads(rt_file.read_text(encoding="utf-8-sig")) if rt_file.is_file() else {}
        print(
            json.dumps(
                build_evidence_views(
                    cat,
                    man,
                    routes,
                    view=args.view,
                    dimension=args.dimension,
                    start_pts=args.start_pts,
                    end_pts=args.end_pts,
                    root=args.root,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
