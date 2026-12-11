"""Full-source and sampled D1-D6 indexing with real source clocks and independent dimension control."""

from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import math
import os
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter
from typing import NamedTuple
from unittest.mock import patch

import cv2
import numpy as np

from p1.core import Parameters
from .clock import frame_id, probe_source, raster_stream
from .window_admission import d5_parallel_admission
from .window_budget import cgroup_memory_headroom, d5_parallel_budget

ALL_DIMENSIONS = ("D1", "D2", "D3", "D4", "D5", "D6")


def resolve_visureach_runtime(runtime_root: str | Path | None = None) -> Path:
    """Locate the VisuReach offline runtime directory (python/ and vendor/P2_24)."""
    candidates: list[Path] = []
    if runtime_root is not None:
        candidates.append(Path(runtime_root))
    env_path = os.environ.get("EVIDENWEFT_VISUREACH_RUNTIME")
    if env_path:
        candidates.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.append(repo_root.parent / "dsh-visureach" / "video_observer_offline060")
    for cand in candidates:
        resolved = cand.resolve()
        if (resolved / "python").is_dir() and (resolved / "vendor" / "P2_24").is_dir():
            return resolved
    raise FileNotFoundError(
        "VisuReach runtime root (python/ and vendor/P2_24) not found; "
        "pass runtime_root or set EVIDENWEFT_VISUREACH_RUNTIME."
    )


def _attach_runtime_paths(runtime_root: Path) -> None:
    for entry in (str(runtime_root / "vendor" / "P2_24"), str(runtime_root / "python")):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def low_level_scan(
    video_path: str | Path,
    stream: dict,
    clock: list[dict],
    *,
    width: int = 320,
    parameters: Parameters | None = None,
) -> dict:
    """Compute adjacent grayscale MAD and 4x6 tile cues across the exact source clock."""
    params = parameters or Parameters()
    height = max(8, round(stream["height"] * width / stream["width"]))
    last = None
    receipts: list[dict] = []
    edges: list[dict] = []
    started = perf_counter()
    for row, bgr in zip(clock, raster_stream(video_path, (width, height), len(clock)), strict=True):
        current = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        receipts.append(dict(row))
        if last is not None:
            diff = cv2.absdiff(last, current).astype(np.float32) / 255.0
            tiles = [
                float(np.mean(tile))
                for strip in np.array_split(diff, 4)
                for tile in np.array_split(strip, 6, axis=1)
            ]
            raw = float(diff.mean())
            reasons = []
            if raw >= 0.065:
                reasons.append("global_raw_contrast")
            if max(tiles) >= params.pixel_change:
                reasons.append("local_tile_contrast")
            prev_row = clock[row["frame"] - 1]
            edges.append(
                {
                    "source_indices": [prev_row["frame"], row["frame"]],
                    "pts": [prev_row["pts"], row["pts"]],
                    "raw_mad": raw,
                    "tile_mad": tiles,
                    "cues": reasons,
                }
            )
        last = current
    return {
        "raster_count": len(receipts),
        "analysis_size": [width, height],
        "frames": receipts,
        "edges": edges,
        "seconds": perf_counter() - started,
        "cue_thresholds": {"global_raw_mad": 0.065, "max_tile_mad": params.pixel_change},
    }


def index_full_source(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    runtime_root: str | Path | None = None,
    disabled_dimensions: tuple[str, ...] | list[str] = (),
    fps_mode: str = "all_real_pts",
    sample_fps: float = 5.0,
    frame_limit: int = 0,
    window_seconds: int = 30,
    keep_analysis: bool = False,
) -> dict:
    """Index a source video with D1-D6 nominations over real source clocks (full or sampled)."""
    disabled = tuple(dict.fromkeys(disabled_dimensions))
    invalid = set(disabled) - set(ALL_DIMENSIONS)
    if invalid:
        raise ValueError(f"Unknown dimensions in disabled_dimensions: {sorted(invalid)}")
    if fps_mode not in ("all_real_pts", "sampled"):
        raise ValueError(f"fps_mode must be 'all_real_pts' or 'sampled', got {fps_mode!r}")

    video = Path(video_path).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    rt = resolve_visureach_runtime(runtime_root)
    _attach_runtime_paths(rt)

    import navigation as wave_module
    import resumable
    from if16_research import nominate as engine
    from if16_research.common import frame_key
    from if16_research.select import merge
    from if17_research.catalog import build_catalog
    from v05.engine import CFG

    started = perf_counter()
    stream, clock = probe_source(video)
    counts: Counter = Counter()
    forecasts: list[dict] = []

    if fps_mode == "all_real_pts":
        original_describe = resumable.describe
        original_nominate = resumable.nominate

        def full_describe(path, root, fps, limit, width, window, disabled=()):
            source, _ = original_describe(path, root, fps, limit, width, window, disabled)
            frames = [
                {
                    "sample": i,
                    "source_frame": row["frame"],
                    "pts": row["pts"],
                    "pts_time": str(row["seconds"]),
                    "t": row["seconds"],
                    "time_base": stream["time_base"],
                }
                for i, row in enumerate(clock)
            ]
            source = source | {"sampled_frame_count": len(frames), "sampling_downgrade": None}
            cache = root / "source.json"
            sig = json.loads(cache.read_text(encoding="utf-8"))["signature"] | {"study_mode": "C_all_real_pts"}
            resumable.atomic(cache, {"signature": sig, "source": source, "frames": frames})
            return source, frames

        def measured_nominate(frames, source, disabled=()):
            proposals, fg, pair = original_nominate(frames, source, disabled=disabled)
            counts["complete_nominator_calls"] += 1
            counts["adjacent_registration_and_residual_pairs"] += len(pair)
            for i, (frame, state) in enumerate(zip(frames, fg)):
                refs = [frames[r["sample"]] for r in state["comparisons"]]
                forecasts.append(
                    {
                        "pts": frame["pts"],
                        "sharpness": frame["sharpness"],
                        "neighborhood_state": state["state"],
                        "neighborhood_pts": [r["pts"] for r in refs],
                        "neighborhood_components": len(state["candidates"]),
                        "pair_from_pts": frames[i - 1]["pts"] if i in pair else None,
                        "pair": pair.get(i),
                    }
                )
            return proposals, fg, pair

        with patch.object(resumable, "describe", full_describe), patch.object(resumable, "nominate", measured_nominate):
            frames, source, proposals, window_count, resumed = resumable.scan(
                video, out, sample_fps, 0, CFG["width"], window_seconds, disabled
            )
    else:
        frames, source, proposals, window_count, resumed = resumable.scan(
            video, out, sample_fps, frame_limit, CFG["width"], window_seconds, disabled
        )

    library = merge(frames, source, proposals)
    native = {
        frame_key(source, row): {
            "source_path": str(video),
            "source_frame": row["source_frame"],
            "pts": row["pts"],
            "time_base": row["time_base"],
            "width": stream["width"],
            "height": stream["height"],
            "materialized": False,
        }
        for row in library
    }
    catalog_rows = build_catalog(library, source, native, out)
    nominated = {row["frame_id"] for row in catalog_rows}

    sampling_meta = (
        {"kind": "all_real_pts", "fps": None, "downgrade": None}
        if fps_mode == "all_real_pts"
        else {
            "kind": "sampled",
            "fps": sample_fps,
            "configured_limit": frame_limit,
            "applied_limit": frame_limit or None,
            "downgrade": source.get("sampling_downgrade"),
        }
    )
    wave_fps = (
        1.0 / float(np.median(np.diff([f["t"] for f in frames])))
        if fps_mode == "all_real_pts" and len(frames) > 1
        else sample_fps
    )
    wave = wave_module.build(catalog_rows, source, {"sampling": {"fps": wave_fps}})
    (out / "wave.json").write_text(json.dumps(wave, ensure_ascii=False), encoding="utf-8", newline="\n")

    analysis_dir = None
    if keep_analysis:
        analysis_dir = out / "analysis"
        analysis_dir.mkdir(exist_ok=True)
        for frame in frames:
            if frame_key(source, frame) in nominated and "image" in frame and Path(frame["image"]).is_file():
                copyfile(frame["image"], analysis_dir / f"{frame['source_frame']}.png")

    pool = [
        {
            "frame_id": frame_key(source, f),
            "source_frame": int(f["source_frame"]),
            "pts": int(f["pts"]),
            "seconds": float(f["t"]),
            "in_catalog": frame_key(source, f) in nominated,
        }
        for f in frames
    ]
    dim_counts: dict[str, int] = defaultdict(int)
    for row in catalog_rows:
        for nom in row["nominations"]:
            dim_counts[nom["dimension_id"]] += 1

    manifest = {
        "video_sha256": source["sha256"],
        "video_path": str(video),
        "bytes": video.stat().st_size,
        "probe": source["probe"],
        "time_base": source["time_base"],
        "start": source["start"],
        "end": source["end"],
        "source_frame_count": source["source_frame_count"],
        "duration_seconds": source["end"] - source["start"],
        "sampled_frame_count": len(frames),
        "catalog_frame_count": len(catalog_rows),
        "analysis_windows": window_count,
        "window_receipts_reused": resumed,
        "nomination_counts": dict(sorted(dim_counts.items())),
        "sampling": sampling_meta,
        "pool": pool,
        "catalog_path": str(out / "catalog.json"),
        "wave_path": str(out / "wave.json"),
        "wave_summary": {
            "points": len(wave["points"]),
            "cues": len(wave["cues"]),
            "unknown_intervals": len(wave["unknown_intervals"]),
        },
        "index_path": str(out / "index.json"),
        "analysis_path": str(analysis_dir) if analysis_dir else None,
        "disabled_dimensions": list(disabled),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    receipt = {
        "fps_mode": fps_mode,
        "source_sha256": source["sha256"],
        "time_base": source["time_base"],
        "source_frame_count": len(clock),
        "sampled_frame_count": len(frames),
        "catalogue_pts": [int(r["pts"]) for r in catalog_rows],
        "counts": dict(counts),
        "measurements": sorted(forecasts, key=lambda r: r["pts"]),
        "seconds": perf_counter() - started,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return manifest


def _boxes_overlap_f(a, b) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def _extract_roi_components(
    delta_sub: np.ndarray,
    full_w: int,
    full_h: int,
    gx0: int,
    gy0: int,
    gx1: int,
    gy1: int,
    roi_float: list[float],
    cfg: dict,
    components_cfg: dict,
) -> tuple[list[dict] | None, str, bool]:
    mask = np.uint8(delta_sub >= components_cfg["delta"])
    if (int(mask.sum()) / max(1, full_w * full_h)) > components_cfg["max_component_area_fraction"]:
        return [], "too_much_foreground_for_static_reference_proposal", False
    if not mask.any():
        return [], "no_candidate_component", False
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    sub_w, sub_h = gx1 - gx0, gy1 - gy0
    bounds = cfg["border_px"]
    max_area = full_w * full_h * cfg["max_region_fraction"]
    found_any = False
    compact = []
    for k in range(1, n):
        cx, cy, cw, ch, area = map(int, stats[k])
        if area < components_cfg["min_component_pixels"] or min(cw, ch) < 2:
            continue
        found_any = True
        gbox = [gx0 + cx, gy0 + cy, cw, ch]
        if not _boxes_overlap_f(gbox, roi_float):
            continue
        touches_interior = (
            (gx0 > 0 and cx == 0)
            or (gy0 > 0 and cy == 0)
            or (gx1 < full_w and cx + cw == sub_w)
            or (gy1 < full_h and cy + ch == sub_h)
        )
        if touches_interior:
            return None, "needs_closure_expansion", True
        x, y, rw, rh = gbox
        occupancy = area / (rw * rh)
        if (
            x < bounds
            or y < bounds
            or x + rw > full_w - bounds
            or y + rh > full_h - bounds
            or occupancy < cfg["minimum_compactness"]
            or area > max_area
        ):
            continue
        values = delta_sub[cy : cy + ch, cx : cx + cw]
        score = float(values[values >= components_cfg["delta"]].mean()) * occupancy * math.sqrt(area)
        compact.append(
            {
                "bbox": gbox,
                "center": [float(centers[k][0]) + gx0, float(centers[k][1]) + gy0],
                "area": area,
                "compactness": occupancy,
                "local_strength": score,
            }
        )
    chosen = sorted(compact, key=lambda item: (-item["local_strength"], item["bbox"]))[: cfg["maximum_regions_per_frame"]]
    state = ("candidate_components" if chosen else ("components_rejected_by_shape_gate" if found_any else "no_candidate_component"))
    return chosen, state, False


def _load_reg_cache(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _nominate_guarded_roi(
    frames: list[dict],
    source: dict,
    requested: set[str],
    roi_info: dict,
    storage: Path,
    window: int,
    ranking_scope: str,
    counts: Counter,
    motion_cache: dict | None = None,
) -> tuple[dict[str, list], dict]:
    """Run D1-D6 over one window with global registration sharing and guarded ROI D1/D2/D3."""
    from if09_research import subjects
    from if16_research.common import COMPONENTS, RULES
    from if16_research.nominate import nominate, pair_observations, proposal, register
    from p1.core import Parameters, pair_metrics
    from .demand import write_json

    spatial_dims = requested & {"D1", "D2", "D3"}
    if ranking_scope == "global_filtered" or not spatial_dims:
        return nominate(frames, source, requested=requested)[0], {
            "guard_analysis_xywh": [0, 0, roi_info["analysis_size"][0], roi_info["analysis_size"][1]] if roi_info else None,
            "support_neighborhood_px": 0,
            "closure_expansions": 0,
        }

    cfg = RULES["local"]
    w, h = roi_info["analysis_size"]
    roi_bounds = roi_info["roi_analysis_bounds"]
    roi_float = roi_info["roi_analysis_xywh_float"]
    keys = [f'{source["sha256"]}:{f["source_frame"]}:{f["pts"]}:{f["time_base"]}' for f in frames]

    reg_dir = storage / "registration"
    motion_path = reg_dir / f"win-{window}-motion.json"
    fg_reg_path = reg_dir / f"win-{window}-fg-reg.json"

    need_motion = bool(requested & {"D2", "D4", "D5"})
    motion: dict[int, dict] = {}
    if need_motion:
        saved_motion = _load_reg_cache(motion_path)
        motion_dirty = False
        params = Parameters()
        for i in range(1, len(frames)):
            sk = str(i)
            if sk in saved_motion:
                motion[i] = saved_motion[sk]
                counts["registration_cache_hits"] += 1
            elif motion_cache is not None and (window, "m", i) in motion_cache:
                motion[i] = motion_cache[(window, "m", i)]
                counts["registration_cache_hits"] += 1
            else:
                m = pair_metrics(frames[i - 1]["gray"], frames[i]["gray"], params)
                motion[i] = m
                saved_motion[sk] = m
                if motion_cache is not None:
                    motion_cache[(window, "m", i)] = m
                motion_dirty = True
                counts["registration_pairs_computed"] += 1
        if motion_dirty and reg_dir is not None:
            write_json(motion_path, saved_motion)

    proposals: dict[str, list] = defaultdict(list)
    closure_expansions = 0

    # Global dimensions (D4, D5, D6) preserve exact global context.
    global_dims = requested & {"D4", "D5", "D6"}
    need_global_fg = "D5" in global_dims
    fg_global = None
    if need_global_fg:
        with patch("if16_research.nominate.charts", lambda _: motion):
            std_out, fg_global, _ = nominate(frames, source, requested=global_dims | (spatial_dims if False else set()))
        for d in global_dims:
            proposals[d] = std_out[d]
    else:
        if "D4" in requested:
            for i, m in motion.items():
                a, b = frames[i - 1 : i + 1]
                if min(a["sharpness"], b["sharpness"]) < 8:
                    continue
                shift = math.hypot(m["dx"], m["dy"])
                if m["motion_supported"] and shift >= 0:
                    root = f"{keys[i - 1]}|{keys[i]}:phase_motion"
                    proposals["D4"].append(
                        proposal("D4", "registered_view_shift", i, [root], "registered_pair", [keys[i - 1], keys[i]], shift, image_shift_xy=[m["dx"], m["dy"]], world_pose=None)
                    )
        if "D6" in requested:
            anchors = {round(q * (len(frames) - 1) / 7) for q in range(8)}
            for i in sorted(anchors):
                part = "endpoint" if i in (0, len(frames) - 1) else "coverage_anchor"
                proposals["D6"].append(
                    proposal("D6", part, i, [keys[i]], "source_time", [keys[i]], 0.0, bounded_scope="current analysis span")
                )

    guard_boxes: list[tuple[int, int, int, int]] = []
    max_pad = 0

    # Guarded ROI D2
    if "D2" in requested:
        pad_d2 = cfg["max_registration_px"] + cfg["border_px"] + 17
        max_pad = max(max_pad, pad_d2)
        gx0 = max(0, roi_bounds[0] - pad_d2)
        gy0 = max(0, roi_bounds[1] - pad_d2)
        gx1 = min(w, roi_bounds[2] + pad_d2)
        gy1 = min(h, roi_bounds[3] + pad_d2)
        guard_boxes.append((gx0, gy0, gx1, gy1))
        gw, gh = gx1 - gx0, gy1 - gy0

        for i, m in motion.items():
            a, b = frames[i - 1 : i + 1]
            if min(a["sharpness"], b["sharpness"]) < 8:
                continue
            shift = math.hypot(m["dx"], m["dy"])
            if not (m["registration_valid"] and shift <= cfg["max_registration_px"]):
                continue
            root = f"{keys[i - 1]}|{keys[i]}:phase_motion"
            related = [keys[i - 1], keys[i]]
            H = np.float32([[1, 0, m["dx"]], [0, 1, m["dy"]]])
            for x, y, M, dest, role in [
                (a, b, H, i, "local_state_comparison_later"),
                (b, a, cv2.invertAffineTransform(H), i - 1, "local_state_comparison_earlier"),
            ]:
                mx = math.ceil(abs(float(M[0, 2]))) + 2
                my = math.ceil(abs(float(M[1, 2]))) + 2
                sx0, sy0 = max(0, gx0 - mx), max(0, gy0 - my)
                sx1, sy1 = min(w, gx1 + mx), min(h, gy1 + my)
                M_local = np.float32([[M[0, 0], M[0, 1], float(M[0, 2]) + sx0 - gx0], [M[1, 0], M[1, 1], float(M[1, 2]) + sy0 - gy0]])
                aligned_sub = cv2.warpAffine(x["gray"][sy0:sy1, sx0:sx1], M_local, (gw, gh)).astype(np.float32)
                mask_sub = cv2.warpAffine(np.ones((sy1 - sy0, sx1 - sx0), np.float32), M_local, (gw, gh)) > 0.999
                r_sub = np.abs(aligned_sub - y["gray"][gy0:gy1, gx0:gx1]) / 255.0
                r_sub[~mask_sub] = 0
                best, _, needs_closure = _extract_roi_components(r_sub, w, h, gx0, gy0, gx1, gy1, roi_float, cfg, COMPONENTS)
                if needs_closure:
                    closure_expansions += 1
                    aligned_full = cv2.warpAffine(x["gray"], M, (w, h)).astype(np.float32)
                    mask_full = cv2.warpAffine(np.ones((h, w), np.float32), M, (w, h)) > 0.999
                    r_full = np.abs(aligned_full - y["gray"]) / 255.0
                    r_full[~mask_full] = 0
                    best, _, _ = _extract_roi_components(r_full, w, h, 0, 0, w, h, roi_float, cfg, COMPONENTS)
                if best:
                    c = best[0]
                    proposals["D2"].append(
                        proposal(
                            "D2", role, dest, [root], "registered_pair", related,
                            c["local_strength"], c["bbox"], bbox_side="destination",
                            warning="Difference footprint; the component need not belong to a single object.",
                        )
                    )

    # Guarded ROI D1 / D3
    if requested & {"D1", "D3"}:
        pad_fg = (cfg["context_edge_distance_px"] + 16) if "D3" in requested else (cfg["max_registration_px"] + cfg["border_px"] + 17)
        max_pad = max(max_pad, pad_fg)
        gx0 = max(0, roi_bounds[0] - pad_fg)
        gy0 = max(0, roi_bounds[1] - pad_fg)
        gx1 = min(w, roi_bounds[2] + pad_fg)
        gy1 = min(h, roi_bounds[3] + pad_fg)
        guard_boxes.append((gx0, gy0, gx1, gy1))
        gw, gh = gx1 - gx0, gy1 - gy0

        if need_global_fg and fg_global is not None:
            fg_rows = []
            for row in fg_global:
                cs = [c for c in row.get("candidates", []) if _boxes_overlap_f(c["bbox"], roi_float)]
                fg_rows.append(row | {"candidates": cs[: cfg["maximum_regions_per_frame"]]})
        else:
            saved_fg_reg = _load_reg_cache(fg_reg_path)
            fg_reg_dirty = False
            taper = cv2.createHanningWindow((w, h), cv2.CV_32F)
            n_frames = len(frames)
            ycrcb_cache: dict[tuple[int, int, int, int, int], np.ndarray] = {}

            def _get_ycrcb(idx: int, bx0: int, by0: int, bx1: int, by1: int) -> np.ndarray:
                ck = (idx, bx0, by0, bx1, by1)
                if ck not in ycrcb_cache:
                    ycrcb_cache[ck] = cv2.cvtColor(frames[idx]["rgb"][by0:by1, bx0:bx1], cv2.COLOR_BGR2YCrCb).astype(np.float32) / 255.0
                return ycrcb_cache[ck]

            fg_rows = []
            for i, f in enumerate(frames):
                if f["sharpness"] < 8:
                    fg_rows.append({"i": i, "state": "quality_abstention", "candidates": [], "comparisons": []})
                    continue
                warps = []
                compared = []
                for j in range(max(0, i - cfg["neighbor_offset"]), min(n_frames, i + cfg["neighbor_offset"] + 1)):
                    if i == j:
                        continue
                    rk = f"{j}->{i}"
                    if rk in saved_fg_reg:
                        cached_w = saved_fg_reg[rk]
                        warp = np.float32(cached_w) if cached_w is not None else None
                        counts["registration_cache_hits"] += 1
                    elif motion_cache is not None and (window, "fg", j, i) in motion_cache:
                        warp = motion_cache[(window, "fg", j, i)]
                        counts["registration_cache_hits"] += 1
                    else:
                        warp = register(frames[j]["gray"], f["gray"], taper, cfg["max_registration_px"], cfg)
                        saved_fg_reg[rk] = warp.tolist() if warp is not None else None
                        if motion_cache is not None:
                            motion_cache[(window, "fg", j, i)] = warp
                        fg_reg_dirty = True
                        counts["registration_pairs_computed"] += 1
                    if warp is None:
                        continue
                    warps.append((j, warp))
                    compared.append({"frame_id": keys[j], "sample": j, "matrix": warp.tolist()})

                root = f"{keys[i]}:registered_neighborhood"
                if len(warps) < cfg["minimum_comparisons"]:
                    fg_rows.append({"i": i, "state": "registration_abstention", "candidates": [], "comparisons": compared, "root": root})
                    continue

                # Warp only the guarded ROI region with safe shift support
                max_dx = max(abs(float(wp[0, 2])) for _, wp in warps)
                max_dy = max(abs(float(wp[1, 2])) for _, wp in warps)
                mx = math.ceil(max_dx) + 2
                my = math.ceil(max_dy) + 2
                sx0, sy0 = max(0, gx0 - mx), max(0, gy0 - my)
                sx1, sy1 = min(w, gx1 + mx), min(h, gy1 + my)
                warped_list = []
                valid_list = []
                for j, wp in warps:
                    patch_j = _get_ycrcb(j, sx0, sy0, sx1, sy1)
                    wp_local = np.float32([[wp[0, 0], wp[0, 1], float(wp[0, 2]) + sx0 - gx0], [wp[1, 0], wp[1, 1], float(wp[1, 2]) + sy0 - gy0]])
                    warped_j = cv2.warpAffine(patch_j, wp_local, (gw, gh), borderMode=cv2.BORDER_REPLICATE)
                    valid_j = cv2.warpAffine(np.ones((sy1 - sy0, sx1 - sx0), np.float32), wp_local, (gw, gh)) > 0.999
                    warped_list.append(warped_j)
                    valid_list.append(valid_j)

                valid_sub = np.logical_and.reduce(valid_list)
                bg_sub = np.median(np.stack(warped_list), axis=0)
                cur_sub = _get_ycrcb(i, gx0, gy0, gx1, gy1)
                residual_sub = np.max(np.abs(cur_sub - bg_sub), axis=2)
                residual_sub[~valid_sub] = 0

                cs, state, needs_closure = _extract_roi_components(residual_sub, w, h, gx0, gy0, gx1, gy1, roi_float, cfg, COMPONENTS)
                edge_full = False
                if needs_closure:
                    closure_expansions += 1
                    full_warped = []
                    full_valid = []
                    for j, wp in warps:
                        fj_full = _get_ycrcb(j, 0, 0, w, h)
                        full_warped.append(cv2.warpAffine(fj_full, wp, (w, h), borderMode=cv2.BORDER_REPLICATE))
                        full_valid.append(cv2.warpAffine(np.ones((h, w), np.float32), wp, (w, h)) > 0.999)
                    valid_f = np.logical_and.reduce(full_valid)
                    bg_f = np.median(np.stack(full_warped), axis=0)
                    cur_f = _get_ycrcb(i, 0, 0, w, h)
                    res_f = np.max(np.abs(cur_f - bg_f), axis=2)
                    res_f[~valid_f] = 0
                    cs, state, _ = _extract_roi_components(res_f, w, h, 0, 0, w, h, roi_float, cfg, COMPONENTS)
                    bg_for_edge = bg_f
                    edge_full = True
                else:
                    bg_for_edge = bg_sub

                if cs and "D3" in requested:
                    pad_e = cfg["context_edge_distance_px"]
                    if not edge_full:
                        need_full_edge = any(
                            (gx0 > 0 and c["bbox"][0] - pad_e < gx0)
                            or (gy0 > 0 and c["bbox"][1] - pad_e < gy0)
                            or (gx1 < w and c["bbox"][0] + c["bbox"][2] + pad_e > gx1)
                            or (gy1 < h and c["bbox"][1] + c["bbox"][3] + pad_e > gy1)
                            for c in cs
                        )
                        if need_full_edge:
                            full_warped = [
                                cv2.warpAffine(_get_ycrcb(j, 0, 0, w, h), wp, (w, h), borderMode=cv2.BORDER_REPLICATE)
                                for j, wp in warps
                            ]
                            bg_for_edge = np.median(np.stack(full_warped), axis=0)
                            edge_full = True
                    stable = np.uint8(np.clip(bg_for_edge[:, :, 0] * 255, 0, 255))
                    edges = cv2.Canny(stable, 48, 124) > 0
                    ex0_off, ey0_off = (0, 0) if edge_full else (gx0, gy0)
                    eh, ew = edges.shape
                    for c in cs:
                        x, y, rw, rh = c["bbox"]
                        lx, ly = x - ex0_off, y - ey0_off
                        sy_e0, sy_e1 = max(0, ly - pad_e), min(eh, ly + rh + pad_e)
                        sx_e0, sx_e1 = max(0, lx - pad_e), min(ew, lx + rw + pad_e)
                        ys, xs = np.nonzero(edges[sy_e0:sy_e1, sx_e0:sx_e1])
                        xx = xs + sx_e0 + ex0_off
                        yy = ys + sy_e0 + ey0_off
                        external = (xx < x - 3) | (xx >= x + rw + 3) | (yy < y - 3) | (yy >= y + rh + 3)
                        if external.any():
                            cx, cy = c["center"]
                            ds = np.hypot(xx[external] - cx, yy[external] - cy)
                            nearest = int(np.argmin(ds))
                            if ds[nearest] <= pad_e:
                                c.update(
                                    context_edge_xy=[int(xx[external][nearest]), int(yy[external][nearest])],
                                    context_image_distance=float(ds[nearest]),
                                )
                fg_rows.append({"i": i, "state": state, "root": root, "comparisons": compared, "candidates": cs or []})
            if fg_reg_dirty:
                write_json(fg_reg_path, saved_fg_reg)

        for row in fg_rows:
            idx = row["i"]
            for c in row["candidates"]:
                near = [
                    q["i"]
                    for q in fg_rows[max(0, idx - 8) : idx + 9]
                    if q["i"] != idx
                    and abs(frames[q["i"]]["t"] - frames[idx]["t"]) <= cfg["nearby_seconds"]
                    and any(subjects.dist_box(c["bbox"], other["bbox"]) >= 0.35 for other in q["candidates"])
                ]
                rank = c["local_strength"] / math.sqrt(1 + len(near))
                support = [r["frame_id"] for r in row["comparisons"]]
                if "D1" in requested:
                    proposals["D1"].append(
                        proposal(
                            "D1", "localized_visible_residual", idx, [row["root"]], "registered_neighborhood",
                            support, rank, c["bbox"], nearby_overlap_samples=near, component=c,
                            identity=None, explanation="Image-space component measured against a registered temporal median.",
                        )
                    )
                if "D3" in requested and "context_edge_xy" in c:
                    proposals["D3"].append(
                        proposal(
                            "D3", "component_near_repeatable_edge", idx, [row["root"]], "registered_neighborhood",
                            support, rank / (1 + c["context_image_distance"] / 28), c["bbox"],
                            context_edge_xy=c["context_edge_xy"], distance_px=c["context_image_distance"], physical_relation=None,
                        )
                    )

    for values in proposals.values():
        for r in values:
            r["frame_id"] = keys[r["sample"]]

    if guard_boxes:
        ux0 = min(b[0] for b in guard_boxes)
        uy0 = min(b[1] for b in guard_boxes)
        ux1 = max(b[2] for b in guard_boxes)
        uy1 = max(b[3] for b in guard_boxes)
        guard_xywh = [ux0, uy0, ux1 - ux0, uy1 - uy0]
    else:
        guard_xywh = [0, 0, w, h]

    out_dict = {d: proposals.get(d, []) for d in RULES["modules"]}
    return out_dict, {"guard_analysis_xywh": guard_xywh, "support_neighborhood_px": max_pad, "closure_expansions": closure_expansions}


class _DemandWindow(NamedTuple):
    window: int
    frames: list
    ordinals: list
    receipts: dict
    rows: dict
    missing: list
    rasters: dict
    visual: bool


def _ordered_window_results(plans, analyze, parallel):
    if not parallel:
        for plan in plans:
            yield plan, analyze(plan)
        return

    pending = deque()
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="d5-window") as executor:
        def take():
            plan, future = pending.popleft()
            return plan, future.result()

        try:
            while True:
                if len(pending) == 2:
                    yield take()
                try:
                    plan = next(plans)
                except StopIteration:
                    break
                except Exception:
                    # Earlier results and failures retain their serial order.
                    while pending:
                        yield take()
                    raise
                pending.append((plan, executor.submit(analyze, plan)))
            while pending:
                yield take()
        finally:
            for _, future in pending:
                future.cancel()


def index_demand_source(
    video_path, out_dir, *, runtime_root, source_binding, dimensions, bounds_pts=None,
    cache_dir=None, include_wave=False, keep_analysis=False,
    roi=None, ranking_scope="global_filtered", shared_rasters=None, shared_grays=None, motion_cache=None,
    dual_formats=False, feature_storage="off",
):
    """Project nominations from complete original windows onto the requested PTS."""
    from .demand import coverage, read_rasters, roi_to_analysis, select_bounds, support_windows, write_json
    from .clock import frame_id
    from p1.core import quality

    _attach_runtime_paths(resolve_visureach_runtime(runtime_root))
    import navigation
    from if16_research.nominate import nominate
    from if16_research.select import merge
    from if17_research.catalog import build_catalog

    if ranking_scope not in ("global_filtered", "roi_local"):
        raise ValueError(f"Unsupported ranking_scope {ranking_scope!r}")

    cv2.setNumThreads(1)
    stream, clock = source_binding
    dimensions = tuple(d for d in ALL_DIMENSIONS if d in dimensions)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    storage = Path(cache_dir) if cache_dir is not None else out
    lo, hi = select_bounds(clock, bounds_pts)
    windows = support_windows(clock, [lo, hi]) if dimensions else set()
    source = dict(stream, path=str(video_path), probe=stream, time_basis="source_pts_seconds",
                  sampled_frame_count=len(clock))
    f = [
        {"sample": r["frame"], "source_frame": r["frame"], "pts": r["pts"], "t": r["seconds"],
         "time_base": stream["time_base"]}
        for r in clock
    ]
    groups = defaultdict(list)
    for row in f:
        window = int(row["t"] // 30)
        if window in windows:
            groups[window].append(row)

    size = (320, max(8, round(stream["height"] * 320 / stream["width"])))
    roi_info = roi_to_analysis(roi, stream["width"], stream["height"], size[0]) if roi is not None else None
    spatial_dims_req = [d for d in dimensions if d in ("D1", "D2", "D3")]
    global_dims_req = [d for d in dimensions if d in ("D4", "D5", "D6")]
    use_roi_local = bool(roi_info is not None and ranking_scope == "roi_local" and spatial_dims_req)
    eff_ranking_scope = "roi_local" if use_roi_local else "global_filtered"

    counts = Counter()
    combined = {d: [] for d in dimensions}
    supported = []
    observed = [r["pts"] for r in clock if lo <= r["pts"] <= hi]
    analysis_dir = out / "analysis"
    if keep_analysis:
        analysis_dir.mkdir(exist_ok=True)

    raster_pool = shared_rasters if shared_rasters is not None else {}
    gray_pool = shared_grays if shared_grays is not None else {}
    guard_meta = None
    if feature_storage not in ("off", "json", "zlib"):
        raise ValueError("Unknown feature storage format")
    feature_telemetry = []
    if feature_storage != "off":
        from .window_features import WindowFeatures

    # Research mode is opt-in. Hot, mixed, ROI and oversized windows use the
    # original serial path. The bound controls concurrent work, not support.
    parallel = (os.environ.get("EVIDENWEFT_D5_WINDOW_WORKERS") == "2"
                and dimensions == ("D5",) and roi is None and not keep_analysis
                and feature_storage != "off" and len(groups) > 1
                and all(len(frames) * size[0] * size[1] <= 20_000_000
                        for frames in groups.values()))
    if parallel:
        parallel = all(
            not (storage / "nominations" / f"{window}-D5.json").exists()
            and not WindowFeatures(storage, window, frames, size, feature_storage, []).path("foreground").exists()
            for window, frames in groups.items()
        )
    required = d5_parallel_budget(groups, size, dual_formats) if parallel else None

    def plans():
        for window, frames in groups.items():
            receipts = {}
            for d in dimensions:
                if use_roi_local and d in ("D1", "D2", "D3"):
                    receipts[d] = storage / "nominations" / f"roi-{roi_info['roi_digest']}-{window}-{d}.json"
                else:
                    receipts[d] = storage / "nominations" / f"{window}-{d}.json"
            supported.extend(row["pts"] for row in frames)
            ordinals = [row["source_frame"] for row in frames]
            rows = {}
            for d, path in receipts.items():
                if path.is_file():
                    try:
                        rows[d] = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError, ValueError):
                        counts["corrupt_nomination_files_discarded"] += 1
                        path.unlink(missing_ok=True)
            missing = [d for d in dimensions if d not in rows]
            visual = bool(set(missing) - {"D6"}) or keep_analysis
            rasters = {}
            counts["dimension_windows_reused"] += len(rows)
            if missing and visual:
                rasters, decoded = read_rasters(
                    video_path, size, ordinals, storage / "rasters", pix_fmt="rgb24",
                    shared_pool=raster_pool, fallback_dirs=(storage / "catalogue-pixels", storage / "relation" / "raster"),
                    dual_formats=dual_formats,
                )
                counts["raster_emitted_by_decoder"] += decoded
            yield _DemandWindow(window, frames, ordinals, receipts, rows, missing, rasters, visual)

    def analyze(plan):
        local = []
        for frame in plan.frames:
            if plan.visual:
                sf = frame["source_frame"]
                bgr = cv2.cvtColor(plan.rasters[sf], cv2.COLOR_RGB2BGR)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                local.append(frame | {"rgb": bgr, "gray": gray} | quality(gray))
            else:
                local.append(frame)
        if use_roi_local and (set(plan.missing) & {"D1", "D2", "D3"}):
            nominated, meta = _nominate_guarded_roi(
                local, source, set(plan.missing), roi_info, storage, plan.window,
                "roi_local", counts, motion_cache=motion_cache,
            )
            return nominated, meta, None
        if feature_storage != "off" and set(plan.missing) - {"D6"}:
            resolver = WindowFeatures(storage, plan.window, plan.frames, size, feature_storage,
                                      [] if parallel else feature_telemetry, defer_writes=parallel)
            nominated, _, _ = nominate(local, source, requested=plan.missing, feature=resolver)
            return nominated, None, resolver if parallel else None
        nominated, _, _ = nominate(local, source, requested=plan.missing)
        return nominated, None, None

    def if_missing(plan):
        return analyze(plan) if plan.missing else ({}, None, None)

    # Hold the speculative lease until ordered workers have joined, including on
    # failure. Raster retention and catalogue assembly are common to serial work.
    with (d5_parallel_admission(required, cgroup_memory_headroom) as parallel,
          closing(_ordered_window_results(plans(), if_missing, parallel)) as ordered):
        for plan, (nominated, meta, deferred) in ordered:
            if deferred is not None:
                deferred.publish()
                feature_telemetry.extend(deferred.telemetry)
            if meta is not None:
                guard_meta = meta
            rows, rasters = plan.rows, plan.rasters
            for d in plan.missing:
                rows[d] = [reason | {"sample": plan.ordinals[reason["sample"]], "analysis_window": plan.window}
                           for reason in nominated[d]]
                write_json(plan.receipts[d], rows[d])
            if plan.missing:
                counts["dimension_windows_computed"] += len(plan.missing)
            for d in dimensions:
                combined[d].extend(reason for reason in rows[d] if lo <= f[reason["sample"]]["pts"] <= hi)
            if keep_analysis:
                wanted = sorted({reason["sample"] for records in rows.values() for reason in records
                                 if lo <= f[reason["sample"]]["pts"] <= hi})
                if not rasters:
                    rasters, decoded = read_rasters(
                        video_path, size, wanted, storage / "rasters", pix_fmt="rgb24",
                        shared_pool=raster_pool, fallback_dirs=(storage / "catalogue-pixels", storage / "relation" / "raster"),
                    )
                    counts["raster_emitted_by_decoder"] += decoded
                for ordinal in wanted:
                    if not cv2.imwrite(str(analysis_dir / f"{ordinal}.png"), cv2.cvtColor(rasters[ordinal], cv2.COLOR_RGB2BGR)):
                        raise OSError(f"Could not persist analysis raster {ordinal}")

    library = merge(f, source, combined)
    references = {r["frame_id"]: {
        "source_path": str(video_path), "source_frame": r["source_frame"], "pts": r["pts"],
        "time_base": stream["time_base"], "width": stream["width"], "height": stream["height"],
        "materialized": False,
    } for r in library}
    catalog = build_catalog(library, source, references, out)
    present = set(references)
    manifest = {
        "video_path": str(video_path), "video_sha256": stream["sha256"], "time_base": stream["time_base"],
        "start": stream["start"], "end": stream["end"], "probe": stream,
        "source_frame_count": len(clock), "sampled_frame_count": len(clock), "catalog_frame_count": len(catalog),
        "pool": [{"pts": r["pts"], "seconds": r["seconds"], "source_frame": r["frame"],
                  "frame_id": key, "in_catalog": key in present}
                 for r, key in zip(clock, (frame_id(stream["sha256"], r["frame"], r["pts"], stream["time_base"])
                                            for r in clock), strict=True)],
        "catalog_path": str(out / "catalog.json"), "analysis_path": str(analysis_dir) if keep_analysis else None,
    }
    if include_wave:
        wave_fps = 1 / float(np.median(np.diff([r["seconds"] for r in clock]))) if len(clock) > 1 else 5
        wave = navigation.build(catalog, source, {"sampling": {"fps": wave_fps}})
        write_json(out / "wave.json", wave)
    write_json(out / "manifest.json", manifest)

    cov_extra = {
        "capabilities": list(dimensions),
        "ranking_scope": eff_ranking_scope,
        "parity_with_global_filtered": not use_roi_local,
    }
    if roi_info is not None:
        cov_extra["roi_native_xywh"] = roi_info["roi_native_xywh"]
        cov_extra["roi_analysis_bounds"] = roi_info["roi_analysis_bounds"]
        if use_roi_local:
            if guard_meta is None:
                pad_est = (44 if "D3" in spatial_dims_req else 32)
                ux0 = max(0, roi_info["roi_analysis_bounds"][0] - pad_est)
                uy0 = max(0, roi_info["roi_analysis_bounds"][1] - pad_est)
                ux1 = min(size[0], roi_info["roi_analysis_bounds"][2] + pad_est)
                uy1 = min(size[1], roi_info["roi_analysis_bounds"][3] + pad_est)
                g_xywh = [ux0, uy0, ux1 - ux0, uy1 - uy0]
                sup_px = pad_est
                closures = 0
            else:
                g_xywh = guard_meta["guard_analysis_xywh"]
                sup_px = guard_meta["support_neighborhood_px"]
                closures = guard_meta["closure_expansions"]
            sx_inv = stream["width"] / size[0]
            sy_inv = stream["height"] / size[1]
            gx, gy, gw, gh = g_xywh
            gn_x0 = max(0, math.floor(gx * sx_inv))
            gn_y0 = max(0, math.floor(gy * sy_inv))
            gn_x1 = min(stream["width"], math.ceil((gx + gw) * sx_inv))
            gn_y1 = min(stream["height"], math.ceil((gy + gh) * sy_inv))
            cov_extra["actual_computed_region_analysis_xywh"] = g_xywh
            cov_extra["actual_computed_region_native_xywh"] = [gn_x0, gn_y0, gn_x1 - gn_x0, gn_y1 - gn_y0]
            cov_extra["support_neighborhood_px"] = sup_px
            cov_extra["closure_expansions"] = closures
            cov_extra["global_shared_context"] = ["full_frame_phase_registration", "global_area_denominator", "global_sharpness_quality"]
            cov_extra["outside_roi"] = "uncomputed" if not global_dims_req else "computed_for_global_dimensions_only"
            cov_extra["roi_local_note"] = "roi_local evaluates guarded ROI with global registration and global area denominator; candidates inside ROI are not suppressed by stronger changes outside ROI and are NOT strictly subset-equivalent to global_filtered."
        else:
            cov_extra["actual_computed_region_analysis_xywh"] = [0, 0, size[0], size[1]]
            cov_extra["actual_computed_region_native_xywh"] = [0, 0, stream["width"], stream["height"]]
            cov_extra["support_neighborhood_px"] = 0
            cov_extra["global_shared_context"] = ["full_frame_global_computation"]
            cov_extra["outside_roi"] = "computed"
    if feature_telemetry:
        write_json(out / "window-features.json", feature_telemetry)
    return {"coverage": coverage([lo, hi], supported, observed, **cov_extra),
            "stage_counts": dict(counts), "catalog_frame_count": len(catalog)}
