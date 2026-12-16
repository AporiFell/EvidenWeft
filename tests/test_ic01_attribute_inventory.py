"""Verify explicit modes and the exact-carrier dynamic matrix against a real source."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest

from evidenweft_runtime.resampling import attribute_cells, native_inventory, resample_with_context
from test_unified_runtime import _generate_synthetic_clip


class InventoryAndResampling(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("EVIDENWEFT_VISUREACH_RUNTIME"), "set EVIDENWEFT_VISUREACH_RUNTIME")
    def test_original_context_cache_and_actual_continuation(self):
        with TemporaryDirectory() as workspace:
            root = Path(workspace)
            video = _generate_synthetic_clip(root / "sample.mp4")
            options = {"cache_dir": root / "cache", "version": "audit-build-a"}
            data, warm = native_inventory(video, **options)
            self.assertFalse(warm)
            _, warm = native_inventory(video, **options)
            self.assertTrue(warm)
            _, warm = native_inventory(video, **(options | {"version": "audit-build-b"}))
            self.assertFalse(warm)
            pts = sorted(data["points"])
            first = resample_with_context(video, mode="A", target_dimension="D2", inventory=data)
            second = resample_with_context(video, mode="B", target_dimension="D3", inventory=data,
                                           previous_result=first)
            third = resample_with_context(video, mode="C", target_dimension="D3", inventory=data,
                                          previous_result=second)
            self.assertEqual(first["positive_pts"], data["nominations"]["D2"])
            self.assertEqual(second["carrier_pts"], first["positive_pts"])
            self.assertEqual(third["carrier_pts"], second["positive_pts"])
            self.assertFalse(second["new_measurements"])
            self.assertEqual(third["new_measurements"], bool(second["positive_pts"]))
            fourth = resample_with_context(video, mode="D", target_dimension="D2", inventory=data,
                                           previous_result=third, bounds_pts=[pts[2], pts[-3]], roi=[0,0,80,60])
            self.assertTrue(set(fourth["new_pts"]).isdisjoint(fourth["carrier_pts"]))
            self.assertEqual(fourth["carrier_weight"]["n"], len(fourth["carrier_pts"]))
            with self.assertRaisesRegex(ValueError, "bounds exceed"):
                resample_with_context(video, mode="D", target_dimension="D2", inventory=data,
                                      previous_result=fourth, bounds_pts=[pts[0],pts[-1]])
            with self.assertRaisesRegex(ValueError, "another source"):
                resample_with_context(video, mode="B", target_dimension="D2", inventory=data,
                                      previous_result=first | {"source_sha256": "0"*64})

    def test_scope_weight_preserves_unknown_and_joint_counts(self):
        row = lambda d, p: {"value": d, "roots": [f"root:{p}"], "compare_pts": [p], "boxes": []}
        data = {"stream": {"sha256": "fixture", "time_base": "1/1000", "width": 320, "height": 180}, "points": {
            p: {"scope": "orig", "properties": {"D1": row(a, p), "D2": row(b, p)}}
            for p,(a,b) in enumerate([(True, True), (None,False), (False,False), (True,None)])
        }}
        result = attribute_cells(data, {"S": [0,1,1,3], "empty":[]}, ["D2","D1_AND_D2"], include_evidence=True)
        w, detail = result["S"]["D1_AND_D2"]
        self.assertEqual((w["n"],w["pass"],w["fail"],w["unknown"]), (3,1,1,1))
        self.assertEqual(detail["unknown_pts"], [3])
        self.assertEqual(detail["calculation_roots"], ["root:0","root:1","root:3"])
        self.assertIsNone(result["empty"]["D2"][0]["weight"])


if __name__ == "__main__":
    unittest.main()
