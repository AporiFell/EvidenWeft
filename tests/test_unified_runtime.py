"""Deterministic verification suite for evidenweft_runtime (Stage C)."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from evidenweft_runtime import (
    EXPERIMENTAL_CAPABILITIES,
    STABLE_CAPABILITIES,
    build_evidence_views,
    compose_three_valued,
    compute_attribute_weight,
    compute_relations,
    index_full_source,
    list_capabilities,
    low_level_scan,
    plan_dacf_gap,
    probe_source,
    refine_amr_scope,
    resample_with_context,
    sample_references,
)


def _generate_synthetic_clip(path: Path, *, num_frames: int = 18) -> Path:
    rng = np.random.default_rng(202612)
    base = rng.integers(30, 210, size=(180, 320, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (3, 3), 0.7)
    patch = rng.integers(40, 240, size=(36, 36, 3), dtype=np.uint8)
    raw_frames = bytearray()
    for i in range(num_frames):
        frame = np.roll(base, shift=(i * 1, 0), axis=(0, 1)).copy()
        x = 60 + i * 5
        y = 70
        frame[y : y + 36, x : x + 36] = patch
        if i in (8, 9):
            cv2.rectangle(frame, (220, 25), (275, 75), (245, 245, 245), -1)
        raw_frames.extend(frame.tobytes())

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "320x180",
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-video_track_timescale",
        "1000",
        str(path),
    ]
    subprocess.run(cmd, input=bytes(raw_frames), check=True)
    return path


class UnifiedRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls._tmp.name)
        cls.video = _generate_synthetic_clip(cls.tmp_path / "synthetic_ic01.mp4")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_capability_registry_separates_stable_and_experimental(self):
        stable_ids = {c["id"] for c in list_capabilities(status="stable")}
        exp_ids = {c["id"] for c in list_capabilities(status="experimental")}
        self.assertTrue(stable_ids.isdisjoint(exp_ids))
        self.assertIn("full_source_clock", stable_ids)
        self.assertIn("r3_coherent_group", stable_ids)
        self.assertIn("dacf_gap_advisor", exp_ids)
        self.assertIn("dynamic_weight_ranking", exp_ids)
        self.assertTrue(all(not c.requires_agent_validation for c in STABLE_CAPABILITIES))
        self.assertTrue(all(c.requires_agent_validation for c in EXPERIMENTAL_CAPABILITIES))

    def test_full_source_indexing_and_independent_dimension_disable(self):
        out_full = self.tmp_path / "idx_full"
        man_full = index_full_source(self.video, out_full, fps_mode="all_real_pts")
        self.assertEqual(man_full["sampling"]["kind"], "all_real_pts")
        self.assertEqual(man_full["sampled_frame_count"], 18)
        self.assertEqual(len(man_full["pool"]), 18)

        cat_full = json.loads((out_full / "catalog.json").read_text(encoding="utf-8"))
        out_no_d1 = self.tmp_path / "idx_no_d1"
        man_no_d1 = index_full_source(
            self.video, out_no_d1, fps_mode="all_real_pts", disabled_dimensions=["D1"]
        )
        cat_no_d1 = json.loads((out_no_d1 / "catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(man_no_d1["disabled_dimensions"], ["D1"])
        self.assertNotIn("D1", man_no_d1["nomination_counts"])
        # Other dimensions stay identical when D1 is disabled.
        for dim in ("D2", "D3", "D4", "D5", "D6"):
            self.assertEqual(
                man_full["nomination_counts"].get(dim, 0),
                man_no_d1["nomination_counts"].get(dim, 0),
            )
        self.assertTrue(
            all(
                nom["dimension_id"] != "D1"
                for row in cat_no_d1["frames"]
                for nom in row["nominations"]
            )
        )
        self.assertEqual(cat_full["source"]["sha256"], cat_no_d1["source"]["sha256"])

    def test_relations_dacf_amr_resampling_weights_and_views(self):
        out_dir = self.tmp_path / "pipeline"
        manifest = index_full_source(self.video, out_dir, fps_mode="all_real_pts")
        receipt = compute_relations(self.video, out_dir, enabled=("R0", "R3", "R4", "E"), scale="scale")
        self.assertGreater(receipt["unique_comparison_roots"], 0)
        self.assertTrue((out_dir / "routes.json").is_file())
        routes = json.loads((out_dir / "routes.json").read_text(encoding="utf-8"))
        self.assertEqual(routes["source_sha256"], manifest["video_sha256"])

        # Independent toggle: disable E and R4, keep R0/R3 only
        out_r3_only = self.tmp_path / "pipeline_r3"
        index_full_source(self.video, out_r3_only, fps_mode="all_real_pts")
        rec_r3 = compute_relations(self.video, out_r3_only, enabled=("R3",), scale="near")
        self.assertEqual(rec_r3["evolution_records"], 0)

        # Multi-view read-only projections (zero image cost)
        catalog_doc = json.loads((out_dir / "catalog.json").read_text(encoding="utf-8"))
        views = build_evidence_views(catalog_doc, manifest, routes, view="all")
        self.assertEqual(views["image_cost"], 0)
        for key in ("time", "dimension", "temporal_ranges", "spatial", "common_root", "endpoints", "combined"):
            self.assertIn(key, views["views"])

        # DACF advisory plan & AMR scope refinement (zero automatic attachments)
        stream, clock = probe_source(self.video)
        scan_doc = low_level_scan(self.video, stream, clock)
        dacf_plan = plan_dacf_gap(manifest, scan_doc)
        self.assertEqual(dacf_plan["status"], "experimental")
        self.assertTrue(dacf_plan["advisory_only"])
        lo, hi = dacf_plan["scope_bounds_pts"]
        amr_scope = refine_amr_scope(self.video, [lo, hi], roi=dacf_plan["native_roi"], level="nested")
        self.assertEqual(amr_scope["automatic_attachments"], 0)
        self.assertGreaterEqual(len(amr_scope["candidate_pts"]), 2)

        # 1) Sparse sequence resampling on explicit context_pts preserving A and fallback
        prev_snap = {"stage": "A", "pts": [r["pts"] for r in manifest["pool"][:4]]}
        res_sparse = resample_with_context(
            self.video,
            context_pts=[r["pts"] for r in manifest["pool"][::2]],
            target_dimension="D2",
            max_gap_s=0.15,
            previous_result=prev_snap,
        )
        self.assertTrue(res_sparse["fallback_available"])
        self.assertEqual(res_sparse["previous_result_preserved"], prev_snap)
        self.assertGreater(len(res_sparse["points"]), 0)

        # 2) Cross-dimension resampling D2 -> D3 (computes full-clock snapshot of A first, then resamples B)
        res_b = resample_with_context(
            self.video,
            source_dimension="D2",
            target_dimension="D3",
            max_gap_s=0.15,
            previous_result=res_sparse,
        )
        self.assertTrue(res_b["fallback_available"])
        self.assertEqual(res_b["previous_result_preserved"], res_sparse)
        self.assertIsNotNone(res_b["prior_full_clock_snapshot"])
        self.assertGreater(len(res_b["prior_full_clock_snapshot"]), 0)

        # Dynamic attribute weight invariants (n=0 -> None; Strong Kleene; separated reference sampling)
        empty_w = compute_attribute_weight([], {})
        self.assertIsNone(empty_w["weight"])
        self.assertIsNone(empty_w["interval"])
        self.assertIs(compose_three_valued(False, None, "and"), False)
        self.assertIs(compose_three_valued(True, None, "or"), True)

        if res_b["prior_full_clock_snapshot"]:
            native_rows = {int(k): v for k, v in res_b["prior_full_clock_snapshot"].items()}
            pools = {"T": [r["pts"] for r in manifest["pool"][::2]], "D6": [r["pts"] for r in manifest["pool"] if r["in_catalog"]]}
            ref_mix = sample_references(native_rows, pools, dimension="D2")
            self.assertIn("references", ref_mix)


if __name__ == "__main__":
    unittest.main()
