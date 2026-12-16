"""Mechanics only; no synthetic vectors used as semantic experiment results."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from evidenweft_runtime.qcsf.session import Recipe, Session
from evidenweft_runtime.qcsf import session as impl
from evidenweft_runtime.qcsf.aks_l import Timeline, disclose, locate


class Stub:
    """Opaque ordinal features solely for exercising keys and lifetime."""
    def __init__(self, root):
        self.identity = {"decord": "mock", "model": "mock-no-semantics"}

    def text(self, texts):
        return np.eye(4, dtype=np.float32)[[int(t) for t in texts]]

    def reader(self, path, timeline):
        return path

    def decode(self, reader, ids, t):
        return np.array(ids, dtype=np.uint8).reshape(-1, 1, 1, 1)

    def vision(self, rgb, stats):
        return np.eye(4, dtype=np.float32)[[int(x.item()) for x in rgb]]


def probe(path, req):
    if impl.sha(path) != req["sha256"]:
        raise ValueError("source revision mismatch")
    if (req["stream"], req["time_base"]) != (3, [1, 20]):
        raise ValueError("stream/clock mismatch")
    return Timeline(req["sha256"], 3, (1, 20), (1, 2, 5, 6), (1, 1))


class ReuseTests(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        base = Path(d.name)
        self.root = base / "weights"
        self.root.mkdir()
        self.model = self.root / "model"
        self.model.write_bytes(b"frozen")
        self.src = base / "media"
        self.src.write_bytes(b"version 1")
        patches = [mock.patch.dict(impl.LOCK, {"model": impl.sha(self.model)}, clear=True),
                   mock.patch.object(impl, "_ClipCPU", Stub),
                   mock.patch.object(impl, "probe", probe),
                   mock.patch.object(impl, "_probe_id", return_value=("mockprobe", 1))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.q = dict(sha256=impl.sha(self.src), stream=3, time_base=[1, 20], span=[1, 7],
                      queries=[dict(id="A", text="0", object="a", hypothesis="a"),
                               dict(id="B", text="1", object="b", hypothesis="b")],
                      budget=dict(broad=4, local=0, per_query=1, pairs=8, radius_pts=2),
                      low_below=0.1)
        self.s = Session(self.root, batch=2, rgb_bytes=4)
        self.addCleanup(self.s.close)

    def run_once(self, **opts):
        return self.s.locate(self.src, self.q, **opts)

    def test_changed_query_same_support_rebuilds_ranks_and_bindings(self):
        a, field, stats, vectors = self.run_once(return_vectors=True)
        self.assertEqual((stats["model_loads"], stats["decoded_frames"], stats["text_encodings"]),
                         (1, 4, 2))
        self.assertEqual(vectors.request_sha256, field["request_sha256"])
        self.assertEqual(vectors.scorer_sha256, field["scorer_sha256"])
        with self.assertRaises(ValueError):
            vectors[0].setflags(write=True)
        vectors[3].shape = (2, 2)
        self.q["queries"][0]["text"] = "3"
        b, field2, stats, hidden = self.run_once()
        self.assertEqual((stats["model_loads"], stats["decoded_frames"], stats["image_encodings"],
                          stats["probes"], stats["text_encodings"], stats["text_hits"]),
                         (0, 0, 0, 0, 1, 1))
        self.assertEqual(hidden, {})
        self.assertEqual([x["pts"] for x in b["candidates"]], [6, 2])
        self.assertNotEqual(a["field_sha256"], b["field_sha256"])
        self.assertTrue(disclose(b, field2)["proposal_only"])
        with self.assertRaises(ValueError):
            disclose(b, field)
        with Session(self.root) as independent:
            c, fresh, stats, _ = independent.locate(self.src, self.q)
            self.assertEqual(stats["feature_hits"], 0)
            self.assertEqual(stats["model_loads"], 1)
            self.assertEqual(b["candidates"], c["candidates"])
            self.assertEqual(fresh["samples"], field2["samples"])

    def test_partial_overlap_and_unknown_runs_are_request_local(self):
        self.q["budget"].update(broad=2)
        a, f, _, _ = self.run_once()
        self.assertEqual(f["unknown_display_runs"], [[1, 2], [3, 4]])
        self.assertEqual(a["coverage"]["between_pts"], "unknown")
        self.q["budget"].update(local=2)
        _, f, st, _ = self.run_once()
        self.assertEqual((st["feature_hits"], st["decoded_frames"]), (2, 2))
        self.assertEqual(f["unknown_display_runs"], [])
        self.q["span"] = [7, 12]
        b, _, st, _ = self.run_once()
        self.assertEqual(b["status"], "unknown")
        self.assertEqual(st["decoded_frames"], 0)
        self.assertTrue(b["unresolved_alternatives"])

    def test_text_dedup_without_query_identity_collision(self):
        self.q["queries"][1]["text"] = "0"
        b, f, st, _ = self.run_once()
        self.assertEqual(st["text_encodings"], 1)
        self.assertEqual(set(f["samples"][0]["matches"]), {"A", "B"})
        self.assertEqual(len(b["candidates"]), 2)

    def test_stream_or_clock_change_cannot_hit(self):
        self.run_once()
        for key, value in (("stream", 0), ("time_base", [1, 10])):
            with self.assertRaisesRegex(ValueError, "stream/clock"):
                self.s.locate(self.src, self.q | {key:value})
            self.assertEqual(self.run_once()[2]["feature_hits"], 0)

    def test_source_path_revision_and_same_size_rewrite(self):
        self.run_once()
        for revision in ["first", "second"]:
            st = self.run_once(source_revision=revision)[2]
            self.assertEqual((st["clock_hits"], st["feature_hits"], st["rgb_hits"]), (0, 0, 0))
        copy = self.src.with_name("copy")
        copy.write_bytes(self.src.read_bytes())
        self.assertEqual(self.s.locate(copy, self.q)[2]["feature_hits"], 0)
        self.src.write_bytes(b"version 2")
        self.q["sha256"] = impl.sha(self.src)
        self.assertEqual(self.run_once()[2]["feature_hits"], 0)

    def test_mid_call_change_never_escapes_and_purges(self):
        original = Stub.vision

        def mutate(engine, rgb, stats):
            self.src.write_bytes(b"version 2")
            return original(engine, rgb, stats)

        with mock.patch.object(Stub, "vision", mutate):
            with self.assertRaisesRegex(ValueError, "source changed"):
                self.run_once()
        self.src.write_bytes(b"version 1")
        st = self.run_once()[2]
        self.assertEqual((st["model_loads"], st["text_hits"], st["feature_hits"]), (1, 0, 0))

    def test_changed_weights_reject_until_pinned(self):
        self.run_once()
        self.model.write_bytes(b"untrusted")
        with self.assertRaisesRegex(ValueError, "model digest mismatch"):
            self.run_once()
        self.model.write_bytes(b"frozen")
        self.assertEqual(self.run_once()[2]["model_loads"], 1)

    def test_layered_invalidation(self):
        self.run_once()
        recipe = Recipe()
        for layer, counts in [
            ("tokenizer", (0, 0, 0, 0, 2)), ("preprocess", (0, 0, 0, 4, 0)),
            ("decoder", (0, 0, 4, 4, 0)), ("clock", (0, 1, 4, 4, 0)),
            ("model", (1, 0, 0, 4, 2))
        ]:
            recipe = replace(recipe, **{layer:"v2"})
            self.s.reconfigure(recipe)
            st = self.run_once()[2]
            self.assertEqual(tuple(st[k] for k in ("model_loads", "probes", "decoded_frames",
                             "image_encodings", "text_encodings")), counts, layer)
        self.s.reconfigure(Recipe())
        self.assertEqual(self.run_once()[2]["feature_hits"], 0)

    def test_pressure_and_bypass(self):
        with Session(self.root, batch=2, feature_bytes=32, rgb_bytes=4, text_bytes=0,
                     clock_bytes=1) as s:
            for i in range(2):
                _, _, st, _ = s.locate(self.src, self.q)
                self.assertEqual(st["clock_bypasses"], 1)
                self.assertEqual(st["probes"], 1)
                self.assertEqual(st["feature_bytes"], 32)
                self.assertEqual(st["feature_evictions"], 2 if not i else 4)
                self.assertEqual(st["feature_hits"], 0)  # cyclic scan > capacity
                self.assertEqual(st["rgb_hits"], 4*i)
                self.assertEqual(st["text_bypasses"], 2)
        with Session(self.root, feature_bytes=1) as s:
            self.assertEqual(s.locate(self.src, self.q)[2]["feature_bypasses"], 4)

    def test_serial_same_worker_and_closed_state(self):
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda _: self.run_once(), range(8)))
        self.assertEqual(sum(r[2]["model_loads"] for r in rows), 1)
        self.assertEqual(sum(r[2]["decoded_frames"] for r in rows), 4)
        self.assertEqual(len({r[0]["field_sha256"] for r in rows}), 1)
        self.s.close()
        self.s.close()
        with self.assertRaisesRegex(ValueError, "closed"):
            self.run_once()

    def test_disabled_and_budget_rejection(self):
        self.assertEqual(locate(self.q)[0]["status"], "disabled")
        self.q["budget"]["pairs"] = 1
        with self.assertRaisesRegex(ValueError, "budget"):
            self.run_once()
