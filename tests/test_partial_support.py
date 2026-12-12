"""Ablate rank, bracket, incoming motion, clock identity and interrupted writes."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from evidenweft_runtime.indexing import _attach_runtime_paths, resolve_visureach_runtime
from evidenweft_runtime.partial_support import _load, _save, closure


class PartialTests(TestCase):
    def test_clock_gaps_and_boundary(self):
        cfg = dict(neighbor_offset=4, nearby_seconds=.8, bracket_max_s=1.3)
        clock = [0, .1, .8, .81, 1.3, 1.30001, 4, 4.1]
        self.assertEqual(closure(clock, {0}, ["D1"], cfg)[0], {0, 1, 2})
        self.assertEqual(closure(clock, {0}, ["D5"], cfg)[0], set(range(5)))
        self.assertEqual(closure(clock, {6}, ["D5"], cfg)[1], {6})
        self.assertEqual(closure(clock, {0, 7}, ["D5"], cfg)[0], {0, 1, 2, 3, 4, 6, 7})
        self.assertEqual(closure([i/100 for i in range(100)], {50}, ["D3"], cfg),
                         (set(range(42, 59)), set(), set(range(38, 63))))

    def test_consecutive_gap_and_nearby_order(self):
        _attach_runtime_paths(resolve_visureach_runtime())
        from if16_research import nominate as engine
        cfg = engine.RULES["local"]
        ts = [0, .03, .25, .65, .8, 1.3, 1.31, 1.9, 2.5, 4, 4.01, 4.1]
        keys = list(map(str, range(len(ts))))
        fs = [{"t": t} for t in ts]
        dims = ("D1", "D3", "D5")

        def row(i, kind):
            c = dict(bbox=[(i % 2)*40, 0, 10, 10], local_strength=i+1,
                     context_edge_xy=[3, 4], context_image_distance=1)
            return dict(i=i, candidates=[c] if kind == 2 else [], root=keys[i],
                        comparisons=[{"frame_id": keys[i]}]*(3 if kind else 0))

        def observe(rows):
            out = defaultdict(list)
            engine.object_observations(out, fs, keys, rows, cfg, requested=dims)
            return [r for d in dims for r in out[d] if r["sample"] in targets]

        for targets in ({0}, {5}, {2, 7}, {1, 3, 10}):
            centers = closure(ts, targets, dims, cfg)[0]
            for kinds in product(range(3), repeat=6):
                rows = [row(i, k) for i, k in enumerate(kinds+kinds)]
                partial = [r if i in centers else row(i, 0) for i, r in enumerate(rows)]
                self.assertEqual(observe(rows), observe(partial))

    def test_snapshot_identity_and_torn_data(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"v1.bin"
            self.assertEqual(_load(path, "a", {}), ({}, {}))
            fg, edges = {3: {"state": "quality_abstention"}}, {2: [2, 4, {}]}
            _save(path, "a", fg, edges, {})
            self.assertEqual(_load(path, "a", {}), (fg, edges))
            self.assertEqual(_load(path, "b", {}), ({}, {}))
            path.write_bytes(path.read_bytes()[:-1])
            trace = {}
            self.assertEqual(_load(path, "a", trace), ({}, {}))
            self.assertTrue(trace["invalid_memo"])
