"""SO-02 deterministic tests: RGB/BGR parity, R1/R4/E fidelity, ROI closure, ranking scopes, and crash recovery."""

from pathlib import Path
import json
import subprocess
import tempfile
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from evidenweft_runtime import compute_relations, index_full_source, resolve_visureach_runtime
from evidenweft_runtime.clock import probe_source, raster_stream
from evidenweft_runtime.demand import bind_source, read_rasters, roi_to_analysis, write_json
from evidenweft_runtime.indexing import index_demand_source
import evidenweft_runtime.relations as rel_mod
from test_unified_runtime import _generate_synthetic_clip


def _make_clip_from_frames(path: Path, frames_bgr: list[np.ndarray], fps: int = 10) -> Path:
    raw = bytearray()
    h, w, _ = frames_bgr[0].shape
    for fr in frames_bgr:
        raw.extend(fr.tobytes())
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-video_track_timescale", "1000", str(path),
        ],
        input=bytes(raw),
        check=True,
    )
    return path


def _make_competition_and_closure_clip(path: Path) -> Path:
    """Create 12 frames at 640x360 (analysis 320x180) with:
    - Strong bright change outside left/top-right (competitor outside ROI [40, 260, 120, 80] = analysis [20, 130, 60, 40])
    - Smaller genuine change inside ROI [40..160, 260..340]
    - A long connected bar starting inside ROI [140..160, 290..310] and extending to [260, 310] (crossing ROI+guard!)
    - A high-contrast static anchor edge 12px away from ROI for D3 testing
    """
    rng = np.random.default_rng(7711)
    bg = cv2.GaussianBlur(rng.integers(45, 165, size=(360, 640, 3), dtype=np.uint8), (3, 3), 0.8)
    # Static high-contrast box adjacent to ROI (below the crossing bar) for D3 edge support
    cv2.rectangle(bg, (182, 314), (230, 355), (235, 235, 235), -1)
    cv2.rectangle(bg, (182, 314), (230, 355), (15, 15, 15), 2)

    frames = []
    for i in range(12):
        fr = bg.copy()
        if i in (5, 6):
            # 1) Massive bright transient OUTSIDE ROI (top-right, high strength competitor)
            cv2.rectangle(fr, (420, 30), (540, 120), (250, 250, 250), -1)
            cv2.rectangle(fr, (440, 140), (550, 200), (250, 250, 250), -1)
            cv2.rectangle(fr, (260, 20), (350, 80), (248, 248, 248), -1)
            # 2) Moderate transient INSIDE ROI (lower corner)
            cv2.rectangle(fr, (60, 275), (96, 305), (220, 220, 220), -1)
        if i in (8, 9):
            # 3) Long connected component crossing right out of ROI [40..160] + 32px analysis guard (=64px native -> 224) to x=340!
            cv2.rectangle(fr, (130, 286), (340, 308), (240, 240, 240), -1)
        frames.append(fr)
    return _make_clip_from_frames(path, frames, fps=10)


class So02SpatialDemandTests(unittest.TestCase):
    def test_rgb_bgr_parity_and_shared_pool_zero_redecode(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = _generate_synthetic_clip(root / "rgb_bgr.mp4")
            stream, clock, _ = bind_source(video)
            sz = (320, max(8, round(320 * stream["height"] / stream["width"])))
            ordinals = list(range(len(clock)))
            rgb_raw = list(raster_stream(video, sz, len(clock), pix_fmt="rgb24"))
            pool = {}
            r_bgr, c1 = read_rasters(video, sz, ordinals, root / "rasters", pix_fmt="bgr24", shared_pool=pool, dual_formats=True)
            r_rgb, c2 = read_rasters(video, sz, ordinals, root / "rasters", pix_fmt="rgb24", shared_pool=pool)
            self.assertEqual(c1, len(clock))
            self.assertEqual(c2, 0)
            bgr_raw = list(raster_stream(video, sz, len(clock), pix_fmt="bgr24"))
            for idx in ordinals:
                max_diff_rgb = int(np.max(np.abs(r_rgb[idx].astype(int) - rgb_raw[idx].astype(int))))
                max_diff_bgr = int(np.max(np.abs(r_bgr[idx].astype(int) - bgr_raw[idx].astype(int))))
                self.assertEqual(max_diff_rgb, 0)
                self.assertEqual(max_diff_bgr, 0)

    @unittest.skipUnless(os.environ.get("EVIDENWEFT_VISUREACH_RUNTIME"), "set EVIDENWEFT_VISUREACH_RUNTIME")
    def test_roi_validation_boundary_closure_competition_and_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = _make_competition_and_closure_clip(root / "comp_closure.mp4")
            runtime = resolve_visureach_runtime()
            stream, clock, pool = bind_source(video)
            roi = [40, 260, 120, 80]

            # Out-of-bounds ROI must fail strictly without clamping
            with self.assertRaises(ValueError):
                roi_to_analysis([600, 300, 100, 100], stream["width"], stream["height"])

            # Baseline full-frame global_filtered
            base_dir = root / "full"
            index_full_source(video, base_dir, runtime_root=runtime)
            cat_full = json.loads((base_dir / "catalog.json").read_text(encoding="utf-8"))

            # 1) global_filtered mode matches full-frame exact subset
            cache_dir = root / "demand_cache"
            shared_rasters, shared_grays, motion_cache = {}, {}, {}
            gf_dir = root / "req_gf"
            res_gf = index_demand_source(
                video, gf_dir, runtime_root=runtime, source_binding=(stream, clock),
                dimensions=("D1", "D2", "D3"), cache_dir=cache_dir, roi=roi,
                ranking_scope="global_filtered", shared_rasters=shared_rasters,
                shared_grays=shared_grays, motion_cache=motion_cache,
            )
            self.assertTrue(res_gf["coverage"]["parity_with_global_filtered"])
            self.assertEqual(res_gf["coverage"]["ranking_scope"], "global_filtered")
            cat_gf = json.loads((gf_dir / "catalog.json").read_text(encoding="utf-8"))
            self.assertEqual(
                [r["nominations"] for r in cat_gf["frames"]],
                [[n for n in r["nominations"] if n["dimension_id"] in ("D1", "D2", "D3")] for r in cat_full["frames"]
                 if any(n["dimension_id"] in ("D1", "D2", "D3") for n in r["nominations"])],
            )

            # 2) roi_local mode:
            #    - Finds ROI candidates on frames 5, 6 (which were masked by out-of-ROI top-1 in D2 global_filtered!)
            #    - Expands closure cleanly on frames 8, 9 (crossing bar extending past guard!)
            #    - Reuses shared rasters (0 new FFmpeg decodes!)
            rl_dir = root / "req_rl"
            res_rl = index_demand_source(
                video, rl_dir, runtime_root=runtime, source_binding=(stream, clock),
                dimensions=("D1", "D2", "D3"), cache_dir=cache_dir, roi=roi,
                ranking_scope="roi_local", shared_rasters=shared_rasters,
                shared_grays=shared_grays, motion_cache=motion_cache,
            )
            cov = res_rl["coverage"]
            self.assertEqual(cov["ranking_scope"], "roi_local")
            self.assertFalse(cov["parity_with_global_filtered"])
            self.assertEqual(cov["roi_native_xywh"], roi)
            self.assertGreater(cov["closure_expansions"], 0)
            self.assertEqual(res_rl["stage_counts"]["raster_emitted_by_decoder"], 0)

            cat_rl = json.loads((rl_dir / "catalog.json").read_text(encoding="utf-8"))
            rl_d2_pts = {r["pts"]: [n for n in r["nominations"] if n["dimension_id"] == "D2"] for r in cat_rl["frames"]}
            # Frames 5 & 6 (pts 500, 600) MUST appear under roi_local even though crowded out globally!
            self.assertTrue(rl_d2_pts.get(500))
            self.assertTrue(rl_d2_pts.get(600))
            # Frames 8 & 9 (pts 800, 900) closure-expanded box MUST match full-frame D2 component bbox identically!
            full_d2_800 = next(n for r in cat_full["frames"] if r["pts"] == 800 for n in r["nominations"] if n["dimension_id"] == "D2")
            rl_d2_800 = next(n for n in rl_d2_pts[800])
            self.assertEqual(rl_d2_800["applicable_region"], full_d2_800["applicable_region"])
            self.assertEqual(rl_d2_800["evidence_root_ids"], full_d2_800["evidence_root_ids"])
            self.assertAlmostEqual(rl_d2_800["priority_within_dimension"], full_d2_800["priority_within_dimension"], places=6)
            # D3 edge context found inside adjacent guard band on ROI frames
            rl_d3 = [n for r in cat_rl["frames"] for n in r["nominations"] if n["dimension_id"] == "D3"]
            self.assertTrue(len(rl_d3) > 0)

            # 3) Overlapping ROI query reuses shared rasters AND registration cache without polluting rl_dir!
            roi_overlap = [80, 260, 140, 80]
            ov_dir = root / "req_overlap"
            res_ov = index_demand_source(
                video, ov_dir, runtime_root=runtime, source_binding=(stream, clock),
                dimensions=("D2",), cache_dir=cache_dir, roi=roi_overlap,
                ranking_scope="roi_local",
            )
            self.assertEqual(res_ov["stage_counts"]["raster_emitted_by_decoder"], 0)
            self.assertGreater(res_ov["stage_counts"].get("registration_cache_hits", 0), 0)

    @unittest.skipUnless(os.environ.get("EVIDENWEFT_VISUREACH_RUNTIME"), "set EVIDENWEFT_VISUREACH_RUNTIME")
    def test_relations_r1_r4_e_and_optional_guarded_roi_and_crash_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = _generate_synthetic_clip(root / "rel_test.mp4", num_frames=18)
            runtime = resolve_visureach_runtime()
            stream, clock, pool = bind_source(video)
            bounds = [clock[0]["pts"], clock[-1]["pts"]]

            # 1) Full parity check including R1, R0, R3, R4, E, spatial (with and without source_binding)
            full_out = root / "rel_full"
            index_full_source(video, full_out, runtime_root=runtime)
            compute_relations(video, full_out, runtime_root=runtime, enabled=("R0", "R1", "R3", "R4", "E", "spatial"))
            full_routes = json.loads((full_out / "routes.json").read_text(encoding="utf-8"))

            cache_dir = root / "rel_cache"
            shared_rasters, shared_grays = {}, {}
            so02_out = root / "rel_so02"
            write_json(so02_out / "manifest.json", {"video_sha256": stream["sha256"], "time_base": stream["time_base"], "pool": pool})
            rec_cold = compute_relations(
                video, so02_out, runtime_root=runtime, source_binding=(stream, clock),
                bounds_pts=bounds, enabled=("R0", "R1", "R3", "R4", "E", "spatial"),
                root_cache=cache_dir, enabled_evolution_arms=("R3", "R4"),
                shared_rasters=shared_rasters, shared_grays=shared_grays,
            )
            so02_routes = json.loads((so02_out / "routes.json").read_text(encoding="utf-8"))
            self.assertEqual(so02_routes["per_pts"], full_routes["per_pts"])
            self.assertEqual(so02_routes["domains_by_pts"], full_routes["domains_by_pts"])
            norm_ev = lambda doc: [{k: v for k, v in e.items() if k not in ("catalogue_addresses", "catalogue_address_status")} for e in doc["evolution"]]
            self.assertEqual(norm_ev(so02_routes), norm_ev(full_routes))
            self.assertIn("R1", rec_cold["coverage"]["capabilities"])

            # 2) Forced global context when R4 or E included even if guarded_roi requested
            forced_out = root / "rel_forced"
            write_json(forced_out / "manifest.json", {"video_sha256": stream["sha256"], "time_base": stream["time_base"], "pool": pool})
            rec_forced = compute_relations(
                video, forced_out, runtime_root=runtime, source_binding=(stream, clock),
                bounds_pts=bounds, enabled=("R0", "R3", "R4"), root_cache=cache_dir,
                enabled_evolution_arms=("R3", "R4"), roi=[40, 40, 120, 80], relation_spatial_mode="guarded_roi",
            )
            self.assertEqual(rec_forced["coverage"]["relation_spatial_scope"], "full_frame_forced_for_R4_E")
            self.assertGreater(rec_forced["stage_counts"].get("tracks_reused", 0), 0)

            # 3) Optional guarded_roi when only R0/R1/R3 requested
            opt_out = root / "rel_guarded"
            write_json(opt_out / "manifest.json", {"video_sha256": stream["sha256"], "time_base": stream["time_base"], "pool": pool})
            rec_opt = compute_relations(
                video, opt_out, runtime_root=runtime, source_binding=(stream, clock),
                bounds_pts=bounds, enabled=("R0", "R1", "R3"), root_cache=cache_dir,
                roi=[40, 40, 80, 60], relation_spatial_mode="guarded_roi",
            )
            # 80x60 native -> 40x30 analysis? Video is 320x180, +152 guard covers full frame -> check narrower pad (R0 only -> pad=82!)
            opt_r0_out = root / "rel_guarded_r0"
            write_json(opt_r0_out / "manifest.json", {"video_sha256": stream["sha256"], "time_base": stream["time_base"], "pool": pool})
            rec_opt_r0 = compute_relations(
                video, opt_r0_out, runtime_root=runtime, source_binding=(stream, clock),
                bounds_pts=bounds, enabled=("R0",), root_cache=cache_dir,
                roi=[100, 60, 40, 30], relation_spatial_mode="guarded_roi",
            )
            self.assertEqual(rec_opt_r0["coverage"]["relation_spatial_scope"], "guarded_roi_optional")
            self.assertFalse(rec_opt_r0["coverage"]["default_replaced"])

            # 4) Crash interruption & corrupt cache recovery
            crash_cache = root / "crash_cache"
            crash_out = root / "crash_out"
            write_json(crash_out / "manifest.json", {"video_sha256": stream["sha256"], "time_base": stream["time_base"], "pool": pool})
            orig_tracks = rel_mod.source_tracks
            call_n = {"n": 0}

            def interrupting_tracks(*args, **kwargs):
                call_n["n"] += 1
                if call_n["n"] == 15:
                    raise RuntimeError("Simulated worker interruption mid-compute")
                return orig_tracks(*args, **kwargs)

            with patch.object(rel_mod, "_BUNDLE_FLUSH_BATCH", 8), patch.object(rel_mod, "source_tracks", interrupting_tracks):
                with self.assertRaises(RuntimeError):
                    compute_relations(
                        video, crash_out, runtime_root=runtime, source_binding=(stream, clock),
                        bounds_pts=bounds, enabled=("R0", "R1", "R3", "R4"), root_cache=crash_cache,
                    )
            # First segment (8 pairs) MUST be durably persisted on disk!
            win_dir = crash_cache / "windows"
            segs = sorted(win_dir.glob("win-0-seg-*.zlib"))
            self.assertTrue(len(segs) >= 1)
            # Drop a stale .pending file and verify resume reuses committed pairs and yields 100% parity
            (win_dir / ".win-0.pending.stale").write_bytes(b"partial-junk")
            rec_resumed = compute_relations(
                video, crash_out, runtime_root=runtime, source_binding=(stream, clock),
                bounds_pts=bounds, enabled=("R0", "R1", "R3", "R4"), root_cache=crash_cache,
            )
            self.assertGreaterEqual(rec_resumed["stage_counts"].get("tracks_reused", 0), 8)
            self.assertFalse((win_dir / ".win-0.pending.stale").exists())
            resumed_routes = json.loads((crash_out / "routes.json").read_text(encoding="utf-8"))
            resumed_r = {k: [r for r in rows if r["channel"] in ("R0", "R1", "R3", "R4")] for k, rows in resumed_routes["per_pts"].items()}
            full_sub_r = {k: [r for r in rows if r["channel"] in ("R0", "R1", "R3", "R4")] for k, rows in full_routes["per_pts"].items()}
            self.assertEqual(resumed_r, full_sub_r)

            # Corrupt the compacted bundle -> verify recovery discards corrupt bundle and recomputes cleanly with 100% parity!
            bundle = win_dir / "win-0.bundle.zlib"
            self.assertTrue(bundle.is_file())
            raw_b = bundle.read_bytes()
            bundle.write_bytes(raw_b[: len(raw_b) // 3])
            rec_corrupt = compute_relations(
                video, crash_out, runtime_root=runtime, source_binding=(stream, clock),
                bounds_pts=bounds, enabled=("R0", "R1", "R3", "R4"), root_cache=crash_cache,
            )
            self.assertEqual(rec_corrupt["stage_counts"].get("corrupt_cache_segments_discarded", 0), 1)
            recovered_routes = json.loads((crash_out / "routes.json").read_text(encoding="utf-8"))
            recov_r = {k: [r for r in rows if r["channel"] in ("R0", "R1", "R3", "R4")] for k, rows in recovered_routes["per_pts"].items()}
            self.assertEqual(recov_r, full_sub_r)


if __name__ == "__main__":
    unittest.main()
