"""AKS-L research contract, v1. No import-time native/media/ML dependencies."""
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Protocol


def wire(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def digest(obj):
    return hashlib.sha256(wire(obj)).hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi


@dataclass(frozen=True)
class Timeline:
    sha256: str
    stream: int
    time_base: tuple[int, int]
    pts: tuple[int, ...]  # Exact presentation order, not synthesized from frame rate.
    size: tuple[int, int]

    def __post_init__(self):
        require(bool(re.fullmatch("[0-9a-f]{64}", self.sha256)), "bad source hash")
        require(integer(self.stream, 0, 65535), "bad stream")
        require(len(self.time_base) == len(self.size) == 2 and
                all(integer(x, 1, 2**31-1) for x in self.time_base + self.size), "invalid clock/size")
        require(self.pts and all(type(p) is int for p in self.pts) and
                all(a < b for a, b in zip(self.pts, self.pts[1:])), "ambiguous display timeline")


class Scorer(Protocol):
    """Trusted plugin; bind once to one host-selected source and one query group."""
    timeline: Timeline
    identity: dict
    request_sha256: str

    def scores(self, indices: list[int]) -> list[list[float]]:
        """One row per requested display ordinal, one cosine per query in request order."""
        ...

    def finish(self):
        """Must verify source did not change before results are exposed."""
        ...


def validate(req):
    require(set(req) == {"sha256", "stream", "time_base", "span", "queries", "budget", "low_below"},
            "unexpected or missing request fields")
    require(re.fullmatch("[0-9a-f]{64}", req["sha256"]) is not None, "bad source hash")
    require(integer(req["stream"], 0, 65535), "bad stream")
    require(len(req["time_base"]) == 2 and all(integer(x, 1, 2**31-1) for x in req["time_base"]),
            "bad time_base")
    lo, hi = req["span"]
    require(type(lo) is type(hi) is int and lo < hi, "span must be [start_pts, stop_pts)")
    threshold = req["low_below"]
    require(type(threshold) in (int, float) and -1 <= threshold <= 1, "bad low threshold")
    queries = req["queries"]
    require(isinstance(queries, list) and 1 <= len(queries) <= 32, "1..32 queries")
    for q in queries:
        require(set(q) == {"id", "text", "object", "hypothesis"}, "bad query")
        require(all(isinstance(q[k], str) and re.fullmatch("[A-Za-z0-9._-]{1,48}", q[k])
                    for k in ("id", "object", "hypothesis")), "bad query identifiers")
        require(isinstance(q["text"], str) and q["text"].strip() and len(q["text"]) <= 512, "bad text")
    require(len({q["id"] for q in queries}) == len(queries), "duplicate query")
    b = req["budget"]
    require(set(b) == {"broad", "local", "radius_pts", "per_query", "pairs"}, "bad budget")
    require(integer(b["broad"], 1, 65536) and integer(b["local"], 0, 65536)
            and integer(b["radius_pts"], 1, 2**63-1)
            and integer(b["per_query"], 1, 256) and integer(b["pairs"], 1, 262144),
            "integer search/output limits required")
    require((b["broad"] + b["local"]) * len(queries) <= b["pairs"],
            "declared image × query budget exceeded")


def broad(pts, eligible, lo, hi, n):
    # First actual frame in each nonempty equal-time bin. Empty bins stay empty.
    if n >= len(eligible):
        return eligible[:]
    slots = {}
    for i in eligible:
        slots.setdefault((pts[i] - lo) * n // (hi - lo), i)
    return list(slots.values())


def refine(pts, eligible, coarse, rows, width, n):
    """Alternate neighbors around per-query peaks. No coarse hit is an exclusion mask."""
    if not n or not coarse:
        return []
    from bisect import bisect_left, bisect_right

    seeds = [sorted(coarse, key=lambda i: (-rows[i][k], i)) for k in range(len(rows[coarse[0]]))]
    seen = set(coarse)
    chosen = []
    for group in zip(*seeds):
        # One nearest neighbor of each side per seed. Revisit finer scales on a new call.
        for direction in (-1, 1):
            for i in group:
                j = (bisect_left(eligible, i) - 1 if direction < 0 else bisect_right(eligible, i))
                if 0 <= j < len(eligible):
                    other = eligible[j]
                    if other not in seen and abs(pts[i] - pts[other]) <= width:
                        seen.add(other)
                        chosen.append(other)
                        if len(chosen) == n:
                            return sorted(chosen)
    return sorted(chosen)


def runs(indices):
    """Exact half-open runs of unscored *display ordinals*, never inferred time coverage."""
    out = []
    for i in indices:
        if out and out[-1][1] == i:
            out[-1][1] += 1
        else:
            out.append([i, i+1])
    return out


def locate(req, plugin: Scorer | None = None):
    """Return a compact envelope and private pageable state. No evidence authority."""
    validate(req)
    qs, b = req["queries"], req["budget"]
    result = dict(version="aks-l/qcsf-1", proposal_only=True, source=req["sha256"], stream=req["stream"],
                  time_base=req["time_base"], span=req["span"], request_sha256=digest(req),
                  unresolved_alternatives=True, budget=b, low_below=req["low_below"],
                  queries=[{k: q[k] for k in ("id", "object", "hypothesis")} | {"state": "open"}
                           for q in qs], candidates=[], coverage={"state": "unknown"})
    if plugin is None:
        return result | {"status": "disabled"}, {}
    require(plugin.request_sha256 == result['request_sha256'], 'stale scorer request')
    t = plugin.timeline
    require((t.sha256, t.stream, list(t.time_base)) == (req["sha256"], req["stream"], req["time_base"]),
            "source revision/stream/clock mismatch")
    lo, hi = req["span"]
    eligible = [i for i, p in enumerate(t.pts) if lo <= p < hi]
    rows = {}

    def score(indices):
        if not indices:
            return
        matrix = plugin.scores(indices)
        require(len(matrix) == len(indices), "incomplete score batch")
        for i, row in zip(indices, matrix):
            require(len(row) == len(qs) and all(type(v) in (int, float) and math.isfinite(v) and
                                                -1.000001 <= v <= 1.000001 for v in row), "bad score")
            rows[i] = [max(-1., min(1., v)) for v in row]

    coarse = broad(t.pts, eligible, lo, hi, b["broad"])
    score(coarse)
    local = refine(t.pts, eligible, coarse, rows, b["radius_pts"], b["local"])
    score(local)
    plugin.finish()
    sampled = sorted(rows)
    gaps = runs(i for i in eligible if i not in rows)
    result.update(status="proposed" if rows else "unknown", scorer=plugin.identity,
                  native_frame_xywh=[0, 0, *t.size],
                  unavailable={"timing": "not_measured", "relation": "not_measured", "conflict": "not_measured"},
                  coverage=dict(state="sample_points_only" if rows else "unknown",
                                eligible_frames=len(eligible), broad=len(coarse), local=len(local),
                                unknown_frames=len(eligible)-len(rows), unknown_runs=len(gaps),
                                between_pts="unknown", pairs=len(qs)*len(rows)))
    local_set = set(local)
    detail = dict(request_sha256=result["request_sha256"], scorer_sha256=digest(plugin.identity),
                  samples=[], unknown_display_runs=gaps, distributions={})
    if rows:
        ranks = []
        for k, q in enumerate(qs):
            order = sorted(sampled, key=lambda i: (-rows[i][k], i))
            ranks.append({i: j+1 for j, i in enumerate(order)})
            values = [rows[i][k] for i in reversed(order)]
            detail["distributions"][q["id"]] = {
                "min_p25_p50_p75_max": [values[(len(values)-1)*j//4] for j in range(5)],
                "low_samples": sum(v < req["low_below"] for v in values)
            }
            # Keep per-query queues. First pass spreads suggestions, second may fill nearby slots.
            picks = []
            for spread in (True, False):
                for i in order:
                    if len(picks) == b["per_query"]:
                        break
                    if i in picks or (spread and any(abs(t.pts[i]-t.pts[j]) <= b["radius_pts"]
                                                    for j in picks)):
                        continue
                    picks.append(i)
                    p = t.pts[i]
                    result["candidates"].append(dict(
                        query=q["id"], ordinal=i, pts=p, cosine=round(rows[i][k], 6),
                        low=rows[i][k] < req["low_below"],
                        inspect_span=[max(lo, p-b["radius_pts"]), min(hi, p+b["radius_pts"]+1)]))
        for i in sampled:
            row, matches = rows[i], {}
            for k, q in enumerate(qs):
                def rival(field):
                    competitors = [j for j, other in enumerate(qs) if q[field] != other[field]]
                    if not competitors:
                        return None
                    j = max(competitors, key=row.__getitem__)
                    return dict(query=qs[j]["id"], delta=row[k]-row[j])

                matches[q["id"]] = dict(cosine=row[k], rank=ranks[k][i], low=row[k] < req["low_below"],
                                        object_rival=rival("object"), hypothesis_rival=rival("hypothesis"),
                                        timing=None, relation=None, conflict=None)
            detail["samples"].append(dict(ordinal=i, pts=t.pts[i], scale="local" if i in local_set else "broad",
                                          matches=matches))
    result["field_sha256"] = digest(detail)
    return result, detail


def disclose(result, detail, section="samples", offset=0, limit=4):
    """Explicit opt-in detail for the same task only. A hash is not a grant."""
    require(section in ("samples", "unknown_display_runs", "distributions"), "bad section")
    require(integer(offset, 0, 2**31-1) and integer(limit, 1, 32), "page bounds")
    require(result.get("field_sha256") == digest(detail) and
            detail["request_sha256"] == result["request_sha256"] and
            detail["scorer_sha256"] == digest(result["scorer"]), "field does not match")
    values = detail[section]
    if isinstance(values, dict):
        values = list(values.items())
    return dict(proposal_only=True, request_sha256=result["request_sha256"], field_sha256=result["field_sha256"],
                section=section, total=len(values), offset=offset, values=values[offset:offset+limit])
