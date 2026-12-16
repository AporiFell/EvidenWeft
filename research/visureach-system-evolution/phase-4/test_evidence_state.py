from dataclasses import replace
from itertools import product
import unittest

from evidence_state import Evidence, Scope

S = Scope("a"*64, "one", "marker", 1, "1/1000", (4900, 5000, 5100, 5500, 5720, 6000),
          5000, 6000, (16, 16, 48, 48))


def put(book, *rows, scope=S, box=S.roi, **changes):
    markers = [(t, f"original-{t}", value) for t, value in rows]
    proof = dict(source_integrity="verified", semantic_support="requires_independent_review",
                 video_sha256=S.source, items=[
                     dict(integrity="verified", evidence_id=ref, original_sha256="e"*64,
                          redecoded_sha256="e"*64, height=320, width=640,
                          frame=dict(pts=t, source_frame=S.clock.index(t), time_base=S.time_base))
                     for t, ref, _ in markers])
    proof["items"][-1].update(changes)
    book.receive(scope, box, proof, markers)


def cue(book, channel="subtitle", **changes):
    result = dict(source_sha256=S.source, status="completed", result_ref="text",
                  channel=channel, total=1, unfiltered_items={"count": 1},
                  items=[dict(text="I saved the document", start_seconds=5.1, end_seconds=5.5)])
    result.update(changes)
    book.track(S, channel, result)


class TestEvidence(unittest.TestCase):
    def test_all_256_partial_worlds(self):
        # Independent oracle: is every completion forced to the same answer?
        for rows in product([None, "draft", "stored", "unreadable"], repeat=4):
            book = Evidence(S)
            for tick, value in zip(S.ticks, rows, strict=True):
                if value:
                    put(book, (tick, value))
            choices = [(False, True) if r in (None, "unreadable") else (r == "stored",) for r in rows]
            firsts = {S.ticks[w.index(True)] if any(w) else None for w in product(*choices)}
            self.assertEqual(len(firsts) > 1, book.answer("first").status == "unknown")
            if len(firsts) == 1:
                self.assertEqual(book.answer("first").witness, next(iter(firsts)))
            expect = ("present" if None not in firsts else
                      "absent_on_frame_set" if firsts == {None} else "unknown")
            self.assertEqual(expect, book.answer("exists").status)

    def test_wrong_scope_and_mismatch_reject_whole_batch(self):
        book = Evidence(S)
        for key, value in dict(source="b"*64, session="two", task="other", generation=2,
                               time_base="1/90", hi=5500, roi=(1, 1, 10, 10)).items():
            with self.assertRaises(ValueError):
                put(book, (5000, "draft"), scope=replace(S, **{key: value}))
        for wrong in (dict(box=(8, 8, 32, 32)), dict(width=20), dict(integrity="unknown"),
                      dict(redecoded_sha256="a"*64), dict(evidence_id="derived"),
                      dict(frame=dict(source_frame=1, pts=5100, time_base=S.time_base))):
            with self.assertRaises(ValueError):
                put(book, (5000, "stored"), (5100, "draft"), **wrong)
        self.assertFalse(book.visual)
        for t in (4900, 6000):
            with self.assertRaises(ValueError):
                put(book, (t, "stored"))

    def test_gaps_and_reread(self):
        book = Evidence(S)
        put(book, (5100, "draft"), (5100, "draft"), (5500, "unreadable"))
        self.assertEqual(book.slots, 3)
        self.assertEqual(book.gaps(), [(5000, 5000), (5720, 5720)])
        self.assertEqual(book.unreadable, (5500,))
        with self.assertRaises(ValueError):
            put(book, (5100, "stored"))
        for clock in ((5000, 5000), (5100, 5000), (6000,), (5000.0,)):
            with self.assertRaises(ValueError):
                replace(S, clock=clock)

    def test_channels_and_boundaries(self):
        book = Evidence(S)
        cue(book)
        cue(book, "asr", status="dependency_missing")
        self.assertEqual(book.answer("speech").reason, "dependency_missing")
        self.assertEqual(book.answer("exists").status, "unknown")
        put(book, (5100, "draft"), (5500, "stored"))
        self.assertEqual(book.answer("compare", 5100).status, "conflict")
        self.assertEqual(book.answer("compare", 5500).reason, "no_nominal_overlap")
        for kind in ("persistence", "identity", "click"):
            self.assertEqual(book.answer(kind).status, "unknown")

    def test_missing_and_incomplete_text(self):
        for expected, changes in [
            ("partial_page", dict(total=2, next_cursor=1)),
            ("no_match", dict(items=[], total=0)),
            ("checked_empty", dict(items=[], total=0, unfiltered_items=[])),
            ("no_match", dict(items=[dict(text="I saved money")])),
            ("failed", dict(status="failed")),
        ]:
            book = Evidence(S)
            cue(book, **changes)
            self.assertEqual(book.text["subtitle"][:2], (expected, ()))
            self.assertEqual(book.answer("exists").status, "unknown")
        with self.assertRaises(ValueError):
            cue(Evidence(S), source_sha256="e"*64)
