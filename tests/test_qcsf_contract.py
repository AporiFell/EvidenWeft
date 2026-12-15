"""Contract-only score tables (not semantic experiments)."""
from copy import deepcopy
from dataclasses import replace
import unittest

from evidenweft_runtime.qcsf.aks_l import Timeline, digest, disclose, locate, validate, wire


class Table:
    def __init__(self, req):
        self.timeline = Timeline("1"*64, 0, (1, 1000), (17, 19, 23, 55, 60, 80, 150), (40, 80))
        self.identity = {"fixture": "table_only"}
        self.request_sha256 = digest(req)
        self.used = []
        self.finished = False

    def scores(self, ids):
        self.used.extend(ids)
        return [[0.2, 0.3] if i == 2 else [0., -0.1] for i in ids]

    def finish(self):
        self.finished = True


class Contract(unittest.TestCase):
    def setUp(self):
        self.r = dict(sha256="1"*64, stream=0, span=[19, 150], time_base=[1, 1000], low_below=0.1,
                      budget=dict(broad=3, local=2, pairs=10, per_query=3, radius_pts=8),
                      queries=[dict(id=k, object=k, text=k, hypothesis=k) for k in "ab"])
        self.p = Table(self.r)

    def test_disabled(self):
        r, field = locate(self.r)
        self.assertEqual((r["status"], r["coverage"]["state"], field), ("disabled", "unknown", {}))

    def test_explicit_support_and_gaps(self):
        r, f = locate(self.r, self.p)
        self.assertTrue(self.p.finished)
        self.assertEqual(self.p.used, [1, 5, 2])
        self.assertEqual([s["pts"] for s in f["samples"]], [19, 23, 80])
        self.assertEqual(f["unknown_display_runs"], [[3, 5]])
        self.assertEqual(r["coverage"]["unknown_frames"], 2)
        self.assertEqual(r["coverage"]["pairs"], 6)
        self.assertEqual(f["distributions"]["a"]["low_samples"], 2)
        self.assertEqual(len(self.p.used), len(set(self.p.used)))
        self.assertTrue(all(19 <= c["pts"] < 150 for c in r["candidates"]))

    def test_no_exclusion_or_fact_creation(self):
        r, f = locate(self.r, self.p)
        self.assertTrue(r["proposal_only"] and r["unresolved_alternatives"])
        self.assertNotIn(b"evidence_id", wire([r, f]))
        self.assertTrue(all(q["state"] == "open" for q in r["queries"]))
        self.assertTrue(any(c["low"] for c in r["candidates"]))
        row = f["samples"][1]["matches"]["a"]
        self.assertAlmostEqual(row["object_rival"]["delta"], -0.1)
        self.assertEqual(row["hypothesis_rival"]["query"], "b")
        self.assertEqual([row[k] for k in ("timing", "relation", "conflict")], [None]*3)

    def test_empty_temporal_gap(self):
        self.r["span"] = [24, 55]
        r, f = locate(self.r, Table(self.r))
        self.assertEqual((r["status"], r["candidates"], f["samples"]), ("unknown", [], []))

    def test_invalid_budget(self):
        for patch in (dict(broad=True), dict(local=-1), dict(pairs=9), dict(radius_pts=0)):
            r = deepcopy(self.r)
            r["budget"].update(patch)
            with self.assertRaises(ValueError):
                validate(r)

    def test_unknown_key_and_doubled_query(self):
        with self.assertRaises(ValueError):
            validate(self.r | {"source": "other"})
        with self.assertRaises(ValueError):
            validate(self.r | {"queries": self.r["queries"][:1]*2})

    def test_ambiguous_clock(self):
        for pts in ((17, 17), (17, 15), (17, True)):
            with self.assertRaises(ValueError):
                replace(self.p.timeline, pts=pts)

    def test_binding(self):
        for patch in (dict(sha256="2"*64), dict(time_base=(1, 999)), dict(stream=1)):
            p = Table(self.r)
            p.timeline = replace(p.timeline, **patch)
            with self.assertRaises(ValueError):
                locate(self.r, p)
            self.assertEqual(p.used, [])
        with self.assertRaises(ValueError):
            locate(self.r | {"span": [1, 2]}, self.p)

    def test_changed_source(self):
        def changed():
            raise ValueError("source changed")
        self.p.finish = changed
        with self.assertRaises(ValueError):
            locate(self.r, self.p)

    def test_failed_scoring_not_zero(self):
        for bad in ([], [[1]], [[1., float("nan")]]*2, [[1., 1.1]]*2):
            self.p.scores = lambda ids: bad
            with self.assertRaises(ValueError):
                locate(self.r, self.p)

    def test_disclosure(self):
        r, f = locate(self.r, self.p)
        self.assertNotIn("samples", r)
        self.assertEqual(disclose(r, f, offset=1, limit=1)["values"], f["samples"][1:2])
        with self.assertRaises(ValueError):
            disclose(r, f, limit=33)
        with self.assertRaises(ValueError):
            disclose(r | {"request_sha256": "0"*64}, f)
        f["samples"][1]["pts"] = -1
        with self.assertRaises(ValueError):
            disclose(r, f)

    def test_flat_scores_and_no_other_object(self):
        self.p.scores = lambda ids: [[0., 0.] for _ in ids]
        self.r["queries"][1]["object"] = "a"
        self.p.request_sha256 = digest(self.r)
        r, f = locate(self.r, self.p)
        self.assertEqual(r["candidates"][0]["pts"], 19)
        m = f["samples"][0]["matches"]["a"]
        self.assertIsNone(m["object_rival"])
        self.assertEqual(m["hypothesis_rival"]["delta"], 0.)


if __name__ == "__main__":
    unittest.main()
