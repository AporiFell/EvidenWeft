"""Exercise the frozen complete nominator on explicitly verified native clocks."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from inventory import sha, write
from measure_index import peak_working_set
from run import read, tree_identity


def low_level(video, stream, clock, width, parameters):
    height = max(8, round(stream["height"] * width / stream["width"]))
    size = width * height * 3
    last = None
    receipts, edges = [], []
    started = perf_counter()
    command = ["ffmpeg", "-v", "error", "-xerror", "-noautorotate", "-i", str(video),
               "-map", "0:v:0", "-vf", f"scale={width}:{height},format=rgb24",
               "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as worker:
        try:
            for row in clock:
                pixels = worker.stdout.read(size)
                if len(pixels) != size:
                    raise ValueError(f"Raster/PTS join failed at {row['pts']}")
                image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
                current = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                receipts.append(row | {"analysis_rgb_sha256": sha256(pixels).hexdigest()})
                if last is not None:
                    diff = cv2.absdiff(last, current).astype(np.float32) / 255.
                    tiles = [float(np.mean(tile)) for strip in np.array_split(diff, 4)
                             for tile in np.array_split(strip, 6, axis=1)]
                    raw = float(diff.mean())
                    reasons = []
                    if raw >= .065:  # Frozen D5 raw precursor, before registration.
                        reasons.append("global_raw_contrast")
                    if max(tiles) >= parameters.pixel_change:  # Local hypothesis, separately retained.
                        reasons.append("local_tile_contrast")
                    edges.append({"source_indices": [row["frame"]-1, row["frame"]],
                                  "pts": [clock[row["frame"]-1]["pts"], row["pts"]],
                                  "raw_mad": raw, "tile_mad": tiles, "cues": reasons})
                last = current
            if worker.stdout.read(1) or worker.wait():
                raise ValueError("Unexpected decoder output after native clock")
        finally:
            if worker.poll() is None:
                worker.kill()
    return {"raster_count": len(receipts), "analysis_size": [width, height], "frames": receipts,
            "edges": edges, "seconds": perf_counter()-started,
            "cue_thresholds": {"global_raw_mad": .065, "max_tile_mad": parameters.pixel_change}}


def inspection_ranges(edges, coarse_indices, clock):
    ranges = defaultdict(list)
    for edge in edges:
        if edge["cues"]:
            left, right = edge["source_indices"]
            lo = coarse_indices[bisect_right(coarse_indices, left)-1]
            hi = coarse_indices[bisect_left(coarse_indices, right)]
            ranges[(lo, hi)].append(edge)
    return [{"bounds_pts": [clock[lo]["pts"], clock[hi]["pts"]], "source_indices": [lo, hi],
             "start": clock[lo]["seconds"], "end": clock[hi]["seconds"], "edges": rows}
            for (lo, hi), rows in sorted(ranges.items())]


def rate_streams(frames):
    """Retain every target exactly once; assign to closest available ~0.2 s phase."""
    from statistics import median
    if len(frames) < 2:
        return [frames]
    intervals = [b["t"]-a["t"] for a, b in zip(frames, frames[1:])]
    lanes = [[] for _ in range(max(1, round(.2/median(intervals))))]
    for frame in frames:
        index = min(range(len(lanes)), key=lambda i: (
            abs(frame["t"]-lanes[i][-1]["t"]-.2) if lanes[i] else -1, i))
        lanes[index].append(frame)
    return [lane for lane in lanes if lane]


def arm_run(runtime, video, clock, stream, mode, folder, use_indices=None):
    # Loaded only after the launcher has given the frozen runtime import precedence.
    import resumable
    from if16_research import nominate as engine
    from if16_research.common import frame_key
    from if16_research.select import merge
    from if17_research.catalog import build_catalog
    from v05.engine import CFG

    started = perf_counter()
    folder.mkdir()
    describe, original_nominate, registration = resumable.describe, resumable.nominate, engine.register
    counts = Counter()
    forecasts = []
    spans = defaultdict(list)

    def scoped_description(path, root, fps, limit, width, window, disabled):
        source, frames = describe(path, root, fps, limit, width, window, disabled)
        if mode in {"C", "T", "D"}:
            frames = [{"sample": i, "source_frame": row["frame"], "pts": row["pts"],
                       "pts_time": str(row["seconds"]), "t": row["seconds"], "time_base": stream["time_base"]}
                      for i, row in enumerate(clock) if use_indices is None or i in use_indices]
            for i, row in enumerate(frames):
                row["sample"] = i
            source = source | {"sampled_frame_count": len(frames)}
            cache = root/"source.json"
            signature = read(cache)["signature"] | {"study_mode": mode}
            resumable.atomic(cache, {"signature": signature, "source": source, "frames": frames})
        assert source["source_frame_count"] == len(clock)
        assert all(clock[row["source_frame"]]["pts"] == row["pts"] for row in frames)
        return source, frames

    def measured_register(*args):
        counts["neighborhood_registration_attempts"] += 1
        return registration(*args)

    def measure_window(frames, source, disabled=()):
        lanes = rate_streams(frames) if mode == "T" else [frames]
        slot_by_id = {frame_key(source, frame): i for i, frame in enumerate(frames)}
        combined = defaultdict(list)
        for lane in lanes:
            proposals, fg, pair = original_nominate(lane, source, disabled=disabled)
            for dimension, rows in proposals.items():
                if mode == "T" and dimension == "D6":
                    continue
                combined[dimension].extend(dict(row, sample=slot_by_id[row["frame_id"]]) for row in rows)
            spans["pair_seconds"].extend(lane[i]["t"]-lane[i-1]["t"] for i in pair)
            counts["complete_nominator_calls"] += 1
            counts["adjacent_registration_and_residual_pairs"] += len(pair)
            for i, (frame, state) in enumerate(zip(lane, fg)):
                refs = [lane[r["sample"]] for r in state["comparisons"]]
                spans["successful_neighborhood_seconds"].extend(abs(r["t"]-frame["t"]) for r in refs)
                forecasts.append({"pts": frame["pts"], "sharpness": frame["sharpness"],
                                  "neighborhood_state": state["state"], "neighborhood_pts": [r["pts"] for r in refs],
                                  "neighborhood_components": len(state["candidates"]),
                                  "pair_from_pts": lane[i-1]["pts"] if i in pair else None,
                                  "pair": pair.get(i)})
        if mode == "T":
            # D6 uses the original full analysis range, once, independent of geometric phases.
            for i in sorted({round(q*(len(frames)-1)/7) for q in range(8)}):
                key = frame_key(source, frames[i])
                role = "endpoint" if i in (0, len(frames)-1) else "coverage_anchor"
                combined["D6"].append(engine.proposal("D6", role, i, [key], "source_time", [key],
                                                        bounded_scope="current analysis span") | {"frame_id": key})
        return dict(combined), None, None

    with patch.object(resumable, "describe", scoped_description), patch.object(
            resumable, "nominate", measure_window), patch.object(engine, "register", measured_register):
        frames, source, proposals, windows, resumed = resumable.scan(
            video, folder, 10 if mode == "B" else 5, 0, CFG["width"], 30, ())
    library = merge(frames, source, proposals)
    native = {r["frame_id"]: {"source_path": str(video), "source_frame": r["source_frame"],
              "pts": r["pts"], "time_base": r["time_base"], "width": stream["width"], "height": stream["height"],
              "materialized": False} for r in library}
    catalogue = build_catalog(library, source, native, folder)
    receipt = {"mode": mode, "source_sha256": source["sha256"], "time_base": source["time_base"],
               "source_frame_count": len(clock), "raster_count": len(frames), "windows": windows,
               "windows_reused": resumed, "pool": [{k: r[k] for k in ("source_frame", "pts", "t")} for r in frames],
               "counts": counts, "dimensions": {k: len(v) for k, v in proposals.items()},
               "catalogue_pts": [r["pts"] for r in catalogue], "measurements": sorted(forecasts, key=lambda r: r["pts"]),
               "span_seconds": {k: dict(zip(("min", "p50", "max"), np.quantile(v, [0,.5,1]).tolist()))
                                for k, v in spans.items() if v},
               "seconds": perf_counter()-started, "process_peak_working_set_bytes": peak_working_set()}
    write(folder/"receipt.json", receipt)
    return frames


def run(args):
    cv2.setNumThreads(1)
    runtime = args.runtime.resolve()
    frozen = read(Path(__file__).with_name("B0.json"))["runtime_tree_sha256"]
    assert tree_identity(runtime) == frozen
    sys.path[:0] = [str(runtime/"python"), str(runtime/"vendor/P2_24")]
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from evidenweft_phase1.source_review import timeline
    from p1.core import Parameters
    from v05.engine import CFG

    assets = read(args.vault)["assets"]
    cases = read(args.cases)
    requested = args.select or sorted(cases)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in requested:
        source = next(Path(p) for p in assets[cases[name]]["local_aliases"]
                      if Path(p).is_file() and sha(Path(p)) == cases[name])
        stream, clock = timeline(source)
        folder = args.out/name
        folder.mkdir()
        write(folder/"clock.json", {"source_sha256": cases[name], "stream": stream, "frames": clock})
        coarse = arm_run(runtime, source, clock, stream, "A", folder/"A")
        assert len(coarse) == len({r["pts"] for r in coarse})
        scan = low_level(source, stream, clock, CFG["width"], Parameters())
        coarse_indices = [r["source_frame"] for r in coarse]
        ranges = inspection_ranges(scan["edges"], coarse_indices, clock)
        write(folder/"base_scan.json", scan | {"investigation_ranges": ranges})
        selected = set(coarse_indices)
        for edge in scan["edges"]:
            if edge["cues"]:
                selected.update(edge["source_indices"])
        for mode in ("B", "C", "T", "D"):
            arm_run(runtime, source, clock, stream, mode, folder/mode, selected if mode == "D" else None)
        print(name, len(clock), len(selected), len(ranges), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("runtime", "vault", "cases", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--select", nargs="+")
    run(cli.parse_args())
