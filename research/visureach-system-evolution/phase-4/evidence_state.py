"""Finite, source-bound development evidence. No product ledger writes or inference from scores."""
from dataclasses import dataclass
from fractions import Fraction
import re


def require(ok):
    if not ok:
        raise ValueError("invalid evidence or scope")


@dataclass(frozen=True)
class Scope:
    source: str
    session: str
    task: str
    generation: int
    time_base: str
    clock: tuple[int, ...]  # complete v:0 frame PTS, indexed by original source_frame
    lo: int
    hi: int                 # exclusive
    roi: tuple[int, int, int, int]  # native xywh

    def __post_init__(self):
        require(re.fullmatch("[a-f0-9]{64}", self.source) and self.session and self.task)
        require(type(self.generation) is int and self.generation >= 0 and Fraction(self.time_base) > 0)
        require(isinstance(self.clock, tuple) and all(type(t) is int for t in (*self.clock, self.lo, self.hi)))
        require(tuple(sorted(set(self.clock))) == self.clock and self.ticks)
        x, y, w, h = self.roi
        require(isinstance(self.roi, tuple) and all(type(i) is int for i in self.roi))
        require(min(x, y) >= 0 and min(w, h) > 0)

    @property
    def ticks(self):
        return tuple(t for t in self.clock if self.lo <= t < self.hi)


@dataclass(frozen=True)
class Answer:
    status: str
    reason: str
    proof_pts: tuple[int, ...] = ()
    witness: int | None = None
    text_ref: str | None = None


class Evidence:
    """One immutable binding per trial. The caller supplies an independently checked source clock."""

    def __init__(self, scope):
        self.scope = scope
        self.visual = {}  # pts -> (marker, original ID, native SHA)
        self.text = {}    # channel -> (search state, nominal ticks, result ID)
        self.slots = 0

    def receive(self, scope, roi, proof, markers):
        """After attachment decoding and RGB comparison. Atomically add a verified batch."""
        require(scope == self.scope and roi == scope.roi and markers)
        require(proof["video_sha256"] == scope.source and proof["source_integrity"] == "verified")
        require(proof["semantic_support"] == "requires_independent_review")
        pending = dict(self.visual)
        for item, (pts, ref, marker) in zip(proof["items"], markers, strict=True):
            frame = item["frame"]
            require(item["integrity"] == "verified" and item["evidence_id"] == ref and ref)
            require(marker in ("stored", "draft", "unreadable") and type(pts) is int and pts in scope.ticks)
            require(frame["pts"] == pts and frame["time_base"] == scope.time_base
                    and frame["source_frame"] == scope.clock.index(pts))
            x, y, w, h = roi
            require(x + w <= item["width"] and y + h <= item["height"])
            sha = item["original_sha256"]
            require(re.fullmatch("[0-9a-f]{64}", sha) and sha == item["redecoded_sha256"])
            row = (marker, ref, sha)
            require(pts not in pending or pending[pts] == row)
            require(all(k == pts or v[1] != ref for k, v in pending.items()))
            pending[pts] = row
        self.visual = pending
        self.slots += len(markers)

    def track(self, scope, channel, result):
        """Single query per channel. A phrase may locate a frame but never fills a visual cell."""
        require(self.scope == scope and channel in ("asr", "subtitle") and channel not in self.text)
        require(result["source_sha256"] == scope.source and result["channel"] == channel)
        status = result["status"]
        ticks = set()
        if status == "completed":
            require(result["result_ref"] and type(result["items"]) is list)
            if result.get("cursor", 0) or result.get("next_cursor") is not None or result["total"] != len(result["items"]):
                status = "partial_page"
            else:
                raw = result["unfiltered_items"]
                count = len(raw) if isinstance(raw, list) else raw["count"]
                require(type(count) is int and count >= len(result["items"]))
                status = "no_match" if count else "checked_empty"
                for row in result["items"]:
                    if " ".join(row["text"].lower().split()).rstrip(".") != "i saved the document":
                        continue
                    lo, hi = (Fraction(str(row[k])) for k in ("start_seconds", "end_seconds"))
                    require(lo < hi)
                    ticks.update(t for t in scope.ticks if lo <= t * Fraction(scope.time_base) < hi)
                    status = "cue" if ticks else "no_aligned_pts"
        else:
            require(status in ("unavailable", "dependency_missing", "unsupported", "failed"))
        self.text[channel] = (status, tuple(sorted(ticks)), result.get("result_ref"))

    @property
    def unseen(self):
        return tuple(t for t in self.scope.ticks if t not in self.visual)

    @property
    def unreadable(self):
        return tuple(sorted(t for t, row in self.visual.items() if row[0] == "unreadable"))

    def gaps(self):
        """Consecutive unseen frame runs, inclusive endpoints. Never interpolates between frames."""
        runs = []
        start = None
        for t in self.scope.ticks:
            if t not in self.visual:
                if start is None:
                    start = t
                last = t
            elif start is not None:
                runs.append((start, last))
                start = None
        if start is not None:
            runs.append((start, last))
        return runs

    def answer(self, kind, at=None):
        """Judgments are only about the synthetic marker in this ROI on this discrete clock."""
        if kind in ("persistence", "click", "identity"):
            return Answer("unknown", "no_direct_evidence_for_" + kind)
        if kind == "speech":
            state = self.text.get("asr", ("not_checked",))[0]
            return Answer("unknown", "speech_requires_independent_check" if state == "cue" else state)
        if kind in ("point", "compare"):
            require(type(at) is int and at in self.scope.ticks)
            if at not in self.visual:
                return Answer("unknown", "unseen_point")
            marker = self.visual[at][0]
            if marker == "unreadable":
                return Answer("unknown", "unreadable")
            if kind == "point":
                return Answer(marker, "visible_marker", (at,), at)
            status, ticks, ref = self.text.get("subtitle", ("not_checked", (), None))
            if at not in ticks:
                return Answer("unknown", "no_nominal_overlap" if status == "cue" else status, (at,))
            return Answer("agreement" if marker == "stored" else "conflict",
                          "subtitle_vs_marker_only", (at,), at, ref)
        require(kind in ("exists", "first"))
        hit = min((t for t, row in self.visual.items() if row[0] == "stored"), default=None)
        if hit is not None and kind == "exists":
            return Answer("present", "witness", (hit,), hit)
        prefix = tuple(t for t in self.scope.ticks if hit is None or t <= hit)
        if any(t not in self.visual for t in prefix):
            return Answer("unknown", "unseen_prefix" if hit is not None else "unseen_frames",
                          () if hit is None else (hit,), hit)
        if any(t in self.unreadable for t in prefix):
            return Answer("unknown", "unreadable", () if hit is None else (hit,), hit)
        if hit is not None:
            return Answer("first", "complete_prefix", prefix, hit)
        return Answer("absent_on_frame_set", "complete_discrete_scope", prefix)
