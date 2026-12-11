"""Check rank, validity, and foreground dependencies independently of catalogue counts."""
from collections import Counter
from itertools import permutations
import json
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from evidenweft_runtime import registered_support as graph
from evidenweft_runtime.indexing import _attach_runtime_paths, resolve_visureach_runtime


class RegisteredSupportTests(TestCase):
    def test_all_orders_and_quantized_ties(self):
        orders = np.array(list(permutations(range(8))), dtype=np.float32).T / 255
        rng = np.random.default_rng(6917)
        for n in range(3, 9):
            ties = rng.integers(0, 5, (n, 39, 57, 3)).astype(np.float32) / 255
            for data in (orders[:n], ties):
                expected = np.median(data, axis=0)
                actual = graph._background(list(data))
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_intersection(self):
        rng = np.random.default_rng(6918)
        for h, w in ((8, 31), (53, 47), (180, 320)):
            ones = np.ones((h, w), np.float32)
            for i in range(96):
                moves = rng.uniform(-7, 7, (3 + i % 6, 2))
                if i < 64:
                    # Probe half-table steps and the neighboring fixed-point rounding ties.
                    moves = np.array([[(i - 32 + .5) / 32 + eps, (32 - i - .5) / 32 - eps]
                                      for eps in (-.5/1024, 0, .5/1024)])
                ms = [np.float32([[1, 0, x], [0, 1, y]]) for x, y in moves]
                exact = np.logical_and.reduce([cv2.warpAffine(ones, m, (w, h)) > .999 for m in ms])
                np.testing.assert_array_equal(graph._validity(w, h, ms), exact)

    def test_foreground(self):
        _attach_runtime_paths(resolve_visureach_runtime())
        from if16_research import nominate as engine
        rng = np.random.default_rng(6919)
        images = rng.integers(0, 256, (17, 48, 64, 3), np.uint8)
        frames = [dict(rgb=im, gray=cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                       sharpness=0 if i == 1 else 20) for i, im in enumerate(images)]
        keys = list(map(str, range(len(frames))))
        for step in (1, 3, 99):
            def run(fn):
                it = iter(range(1, 200))
                def register(*_):
                    i = next(it)
                    if i % step:
                        return np.float32([[1, 0, i % 6 / 13], [0, 1, -i % 5 / 19]])
                with patch.object(engine, "register", register):
                    return json.dumps(fn(frames, keys, engine.RULES["local"]), allow_nan=False)
            stats = Counter()
            self.assertEqual(run(engine.foreground), run(lambda *a: graph.foreground(*a, stats)))
            self.assertLessEqual(stats["peak_colors"], 9)

    def test_feature_first_and_recovery(self):
        import tempfile
        from pathlib import Path
        from test_unified_runtime import _generate_synthetic_clip
        from evidenweft_runtime.demand import bind_source
        from evidenweft_runtime.indexing import index_demand_source
        _attach_runtime_paths(resolve_visureach_runtime())
        from if16_research import nominate as engine

        if not graph.compatible(engine.__file__):
            self.skipTest("Requires pinned CP04 vendor and numeric libraries")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = _generate_synthetic_clip(root / "scope.mp4")
            stream, clock, _ = bind_source(video)

            def project(name, dimension):
                index_demand_source(video, root/name, runtime_root=resolve_visureach_runtime(),
                                    source_binding=(stream, clock), dimensions=[dimension],
                                    cache_dir=root/"cache", feature_storage="zlib")
                return json.loads((root/name/"window-features.json").read_bytes())[0]

            self.assertEqual(project("cold", "D1")["status"], "miss")
            with patch("evidenweft_runtime.demand.read_rasters", side_effect=AssertionError):
                self.assertEqual(project("hot", "D3")["raster_nodes"], 0)
            path, = (root/"cache/features").glob("*-foreground.zlib")
            previous = path.read_bytes()
            path.write_bytes(b"broken")
            self.assertEqual(project("recover", "D5")["status"], "recovered")
            self.assertEqual(previous, path.read_bytes())
