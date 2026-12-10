"""Reliability checks for the shared global-window feature cache."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evidenweft_runtime.window_features import WindowFeatures


class WindowFeatureReliabilityTests(unittest.TestCase):
    def test_reuse_clock_isolation_and_corruption_recovery(self):
        frames = [{"source_frame": 0, "pts": 100, "time_base": "1/1000"},
                  {"source_frame": 1, "pts": 300, "time_base": "1/1000"}]
        with tempfile.TemporaryDirectory() as tmp:
            telemetry = []
            cache = WindowFeatures(Path(tmp), 0, frames, (320, 180), "zlib", telemetry)
            value = {"0": {"dx": 1.25}}
            self.assertEqual(cache("motion", lambda: value), value)
            self.assertEqual(cache("motion", lambda: self.fail("cache miss")), {0: {"dx": 1.25}})
            changed = [frames[0], dict(frames[1], pts=301)]
            other = WindowFeatures(Path(tmp), 0, changed, (320, 180), "zlib", telemetry)
            self.assertEqual(other("motion", lambda: {"1": {"dx": 2}}), {"1": {"dx": 2}})
            size_changed = WindowFeatures(Path(tmp), 0, frames, (320, 181), "zlib", telemetry)
            self.assertEqual(size_changed("motion", lambda: {"2": {"dx": 3}}), {"2": {"dx": 3}})
            path = cache.prefix.with_name(cache.prefix.name + "-motion.zlib")
            raw = bytearray(path.read_bytes())
            raw[-1] ^= 1  # Preserve the length while invalidating the checksum.
            path.write_bytes(raw)
            self.assertEqual(cache("motion", lambda: value), value)
            self.assertEqual([row["status"] for row in telemetry],
                             ["miss", "hit", "miss", "miss", "recovered"])

    def test_existing_motion_is_read_only_and_rejects_corruption(self):
        frames = [{"source_frame": 0, "pts": 100, "time_base": "1/1000"}]
        with tempfile.TemporaryDirectory() as tmp:
            cache = WindowFeatures(Path(tmp), 0, frames, (320, 180), "zlib", [])
            self.assertIsNone(cache.existing_motion())
            self.assertFalse(cache.prefix.parent.exists())
            cache("motion", lambda: {1: {"dx": 2.5}})
            self.assertEqual(cache.existing_motion(), {1: {"dx": 2.5}})
            path = cache.prefix.with_name(cache.prefix.name + "-motion.zlib")
            path.write_bytes(b"damaged")
            self.assertIsNone(cache.existing_motion())
            self.assertEqual(path.read_bytes(), b"damaged")

    def test_feature_cache_write_failure_is_observable(self):
        frames = [{"source_frame": 0, "pts": 0, "time_base": "1/1000"}]
        with tempfile.TemporaryDirectory() as tmp:
            cache = WindowFeatures(Path(tmp), 0, frames, (320, 180), "zlib", [])
            with patch("evidenweft_runtime.window_features.write_bytes_atomic",
                       side_effect=PermissionError("injected feature write failure")):
                with self.assertRaisesRegex(PermissionError, "injected feature write failure"):
                    cache("foreground", lambda: {"regions": []})


if __name__ == "__main__":
    unittest.main()
