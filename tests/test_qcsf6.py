"""Cross-check the QCSF-6 temporal gap on the matched demand implementation."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from evidenweft_runtime import ALL_DIMENSIONS, probe_source, refine_amr_scope, resolve_visureach_runtime
from evidenweft_runtime.indexing import index_demand_source
from if16_research.nominate import nominate
from p1.core import quality
from video_observer_offline060.python.p217_runtime import make_candidates


class Qcsf6Tests(unittest.TestCase):
    def test_explicit_runtime_does_not_fall_back_to_a_neighbor(self):
        with TemporaryDirectory() as empty, self.assertRaises(FileNotFoundError):
            resolve_visureach_runtime(empty)

    def test_selective_features_and_no_work_for_anchors(self):
        gray = np.random.default_rng(4).integers(0, 256, (120, 160), dtype=np.uint8)
        frames = [
            dict(gray=gray, rgb=np.repeat(gray[:, :, None], 3, axis=2),
                 time_base="1/5", t=i/5, pts=i, source_frame=i) | quality(gray)
            for i in range(4)
        ]
        source = {"sha256": "generated", "path": "generated", "probe": {"width": 160, "height": 120}}
        baseline = nominate(frames, source)[0]
        for dim, names in zip(ALL_DIMENSIONS, [
            ["foreground"], ["motion"], ["foreground"], ["motion"], ["foreground", "motion"], []
        ], strict=True):
            with self.subTest(dim=dim):
                calls = []

                def feature(name, compute):
                    calls.append(name)
                    return compute()

                actual, _, _ = nominate(frames, source, requested={dim}, feature=feature)
                self.assertEqual(calls, names)
                self.assertEqual(actual[dim], baseline[dim])
                self.assertTrue(all(not rows for d, rows in actual.items() if d != dim))

    def test_time_filter_does_not_invent_fallback_comparisons(self):
        rows = [dict(frame_id=str(i), t=i, pts=i, nominations=[]) for i in range(4)]
        book = SimpleNamespace(rows=rows, by={r["frame_id"]: r for r in rows},
                               source={"sha256": "fixture"}, case="bounds",
                               compare=Mock(return_value={}), stamp=lambda k: {"id": k})
        rows[0]["nominations"].append(dict(dimension_id="D2", comparison_frame_ids=["1"]))
        self.assertEqual(make_candidates(book, bounds=(2, 3)), ([], []))
        book.compare.assert_not_called()
        rows[0]["nominations"].clear()
        facts, missing = make_candidates(book, bounds=(2.1, 2.9))
        book.compare.assert_called_once_with("2", "3")
        self.assertEqual([f["trigger_kind"] for f in facts], ["no_frozen_visual_trigger"])
        self.assertFalse(missing)

    @unittest.skipUnless(os.environ.get("EVIDENWEFT_VISUREACH_RUNTIME"), "set EVIDENWEFT_VISUREACH_RUNTIME")
    def test_amr_time_demand_uses_real_pts_and_reuses_window_features(self):
        from test_unified_runtime import _generate_synthetic_clip

        with TemporaryDirectory() as folder:
            root = Path(folder)
            video = _generate_synthetic_clip(root / "time.mp4")
            stream, clock = binding = probe_source(video)
            bounds = [clock[2]["pts"], clock[4]["pts"]]
            scope = refine_amr_scope(str(video), bounds, source_binding=binding)
            self.assertEqual(scope["automatic_attachments"], 0)
            self.assertEqual(scope["candidate_pts"], [r["pts"] for r in clock[2:5]])
            for dimension, status in [("D2", "miss"), ("D4", "hit")]:
                out = root / dimension
                result = index_demand_source(
                    video, out, runtime_root=resolve_visureach_runtime(), source_binding=binding,
                    dimensions=[dimension], bounds_pts=bounds, cache_dir=root / "cache", feature_storage="zlib",
                )
                cov = result["coverage"]
                self.assertEqual(cov["output_pts"], scope["candidate_pts"])
                self.assertEqual(cov["support_pts"], [r["pts"] for r in clock])
                self.assertEqual(cov["ranking_scope"], "global_filtered")
                features = json.loads((out / "window-features.json").read_bytes())
                self.assertEqual([(row["feature"], row["status"]) for row in features], [("motion", status)])
                catalog = json.loads((out / "catalog.json").read_bytes())
                self.assertEqual(catalog["source"]["sha256"], stream["sha256"])
                for frame in catalog["frames"]:
                    self.assertIn(frame["pts"], scope["candidate_pts"])
                    self.assertEqual(frame["image_dimensions"], [dimension])
