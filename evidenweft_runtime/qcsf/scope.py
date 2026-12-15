"""Opt-in, proposal-only arbitration on one already authorized, trusted Session receipt.

No ML, decoding, credential or authorization authority. A label is never a feature.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import zip_longest
import json
from statistics import median


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Point:
    ordinal: int
    pts: int
    group: int                  # sampled visual run, never ground truth
    low: bool
    cosine: float
    rgb_delta: int | None


@dataclass(frozen=True)
class Binding:
    source: str
    stream: int
    time_base: tuple
    span: tuple
    request: str
    scorer: str
    field: str
    support: str
    query: str
    k: int


@dataclass(frozen=True)
class HostScope:
    """Trusted host input, not returned by algorithms. Never widens an original grant."""
    binding: Binding
    authorized_span: tuple      # half-open PTS; no authorization -> don't construct a pool
    # Verified (ordinal, pts, sha256 of host damage receipt). No policy reasons accepted.
    damaged: tuple = ()


@dataclass(frozen=True)
class Vote:
    binding: Binding
    role: str
    order: tuple
    exclude: frozenset
    reason: str
    original: bytes             # frozen algorithm-specific output, no scalar normalization


@dataclass(frozen=True)
class Panel:
    binding: Binding
    support: tuple
    hard: tuple                 # (ordinal, objectively verified constraint)
    votes: tuple = ()

    def add(self, vote):
        """An algorithm can append an opinion on existing support, not take others away."""
        check(type(vote) is Vote and vote.binding == self.binding, "unbound or stale opinion")
        check(type(vote.order) is tuple and type(vote.exclude) is frozenset and
              type(vote.original) is bytes and type(vote.reason) is str and vote.reason and
              type(vote.role) is str and vote.role and vote.role not in {v.role for v in self.votes},
              "mutable, duplicate or unnamed opinion")
        available = {p.ordinal for p in self.support} - set(dict(self.hard))
        proposed = set(vote.order)
        check(all(type(i) is int for i in vote.order + tuple(vote.exclude)) and
              len(proposed) == len(vote.order) <= self.binding.k and
              proposed | vote.exclude <= available, "bad address or nomination cap")
        return replace(self, votes=self.votes + (vote,))

    def inspect(self, i):
        """Return the independent states on demand. No vote means unknown, not a veto."""
        point = next((p for p in self.support if p.ordinal == i), None)
        if point is None:
            return {"state": "unknown"}
        if i in dict(self.hard):
            return {"state": "blocked", "reason": dict(self.hard)[i]}
        return dict(state="sample_only", point=point, binding=self.binding,
                    by_role={v.role: ("local_exclusion" if i in v.exclude else
                                      "nominated" if i in v.order else "no_nomination")
                             for v in self.votes})


def admit(binding, support, host):
    """Only a trusted gateway calls this. Hashes bind records, not trust or authorization."""
    check(type(host) is HostScope and host.binding == binding, "host scope mismatch")
    lo, hi = host.authorized_span
    check(type(lo) is type(hi) is int and binding.span[0] <= lo <= hi <= binding.span[1],
          "no wider authorization")
    points = tuple(support)
    check(all(type(p) is Point and type(p.pts) is type(p.ordinal) is int and p.ordinal >= 0
              and binding.span[0] <= p.pts < binding.span[1] for p in points)
          and all(a.ordinal < b.ordinal and a.pts < b.pts for a, b in zip(points, points[1:]))
          and digest([(p.ordinal, p.pts) for p in points]) == binding.support,
          "invalid or mismatched support")
    pts = {p.ordinal: p.pts for p in points}
    blocked = {i: "outside_verified_grant" for i, p in pts.items() if not lo <= p < hi}
    for i, p, receipt in host.damaged:
        check(type(i) is type(p) is int and pts.get(i) == p and type(receipt) is str
              and len(receipt) == 64 and all(c in "0123456789abcdef" for c in receipt),
              "missing or mismatched corruption receipt")
        blocked[i] = "verified_corruption:" + receipt
    return Panel(binding, points, tuple(sorted(blocked.items())))


def authorize_record(record, q, k):
    """Internal adapter for a co-generated Q2 snapshot, not untrusted uploads.

    Caller has already verified grant, source, clock and field; fail closed on mismatch.
    """
    req, r, rows = record["request"], record["result"], record["measured"]
    keys = [x["id"] for x in req["queries"]]
    check(q in keys and type(k) is int and 1 <= k <= req["budget"]["per_query"] and
          r["proposal_only"] is True and r["unresolved_alternatives"] is True and
          r["coverage"]["between_pts"] == "unknown" and r["request_sha256"] == digest(req)
          and r["budget"] == req["budget"] and r["source"] == req["sha256"] and
          r["time_base"] == req["time_base"] and r["stream"] == req["stream"] and
          r["span"] == req["span"] and len(rows) == r["coverage"]["broad"]+r["coverage"]["local"]
          and digest([x[0] for x in rows]) == record["support_sha256"], "bad Q2 receipt")
    j = keys.index(q)
    check(all(len(scores) == len(keys) and -1 <= scores[j] <= 1 for *_, scores in rows),
          "bad measurement")
    pts = tuple(Point(i, p, g, scores[j] < req["low_below"], scores[j], d)
                for i, p, g, d, scores in rows)
    bind = Binding(r["source"], r["stream"], tuple(r["time_base"]), tuple(r["span"]),
                   r["request_sha256"], digest(r["scorer"]), r["field_sha256"],
                   digest([(p.ordinal, p.pts) for p in pts]), q, k)
    return admit(bind, pts, HostScope(bind, bind.span))


def propose(panel, record, role):
    b = panel.binding
    q, k = b.query, b.k
    rows = {x.ordinal: x for x in panel.support}
    check(not panel.hard, "narrower host grant requires fresh upstream evaluation")
    check(b.field == record["result"]["field_sha256"] and
          b.request == record["result"]["request_sha256"], "wrong field")
    if role == "A":
        raw = [x for x in record["result"]["candidates"] if x["query"] == q][:k]
        reason = "weaker_or_equal_within_A_radius"
    elif role == "B":
        raw = record["fusion"][str(k)][q]
        check(all(x["request_sha256"] == b.request and x["scorer_sha256"] == b.scorer
                  and x["proposal_only"] and x["between_pts"] == "unknown" for x in raw),
              "B binding")
        reason = "already_represented_visual_run"
    elif role == "C":
        valid = [x for x in panel.support if x.rgb_delta is not None]
        valid.sort(key=lambda x: (-x.rgb_delta, x.ordinal))
        raw = [{"ordinal": x.ordinal, "pts": x.pts, "rgb_delta": x.rgb_delta}
               for x in valid[:k]]
        reason = "below_median_sampled_change"
    else:
        raise ValueError("unknown provider")
    order = tuple(x["ordinal"] for x in raw)
    for x in raw:
        i = x["ordinal"]
        check(i in rows and rows[i].pts == x["pts"], "wrong address")
        if role in ("A", "B"):
            check(rows[i].low == x["low"] and abs(rows[i].cosine - x["cosine"]) <= 5.1e-7,
                  "different score")
    # Explicit *additional* local redundancy tests, not internal vetoes of Q1/Q2.
    # No inference from mere absence in top K. Do not suppress one's own native output.
    rest = [x for i, x in rows.items() if i not in order]
    if role == "A":
        radius = record["request"]["budget"]["radius_pts"]
        veto = [x.ordinal for x in rest if any(abs(x.pts-rows[i].pts) <= radius and
                                               x.cosine <= rows[i].cosine for i in order)]
    elif role == "B":
        groups = {rows[i].group for i in order}
        veto = [x.ordinal for x in rest if x.group in groups]
    else:
        mid = median(x.rgb_delta for x in valid) if valid else None
        veto = [x.ordinal for x in rest if x.rgb_delta is not None and x.rgb_delta < mid]
    return Vote(b, role, order, frozenset(veto), reason, encode(raw))


def pool_for(record, q, k, partner="B"):
    panel = authorize_record(record, q, k)
    for role in ("A", partner):
        panel = panel.add(propose(panel, record, role))
    return panel


def _merge(queues):
    return list(dict.fromkeys(i for turn in zip_longest(*queues) for i in turn if i is not None))


def _local(v):
    return [i for i in v.order if i not in v.exclude]


def counterfactual(panel, owner):
    """UNSAFE analysis only: replay a veto on peers' frozen queues. Never mutates the panel."""
    veto = next(v.exclude for v in panel.votes if v.role == owner)
    merged = _merge([_local(v) for v in panel.votes])
    return [i for i in merged if i not in veto][:panel.binding.k]


def select(panel, mode="local"):
    """One per-query cap. First-added role breaks ties. No ranks/labels across algorithms."""
    k, votes = panel.binding.k, panel.votes
    if mode in {v.role for v in votes}:
        return list(next(v.order for v in votes if v.role == mode))
    if mode == "union":
        return _merge([v.order for v in votes])[:k]
    check(mode in ("local", "soft", "protect", "marginal"), "unknown or unsafe mode")
    queues = [_local(v) for v in votes]
    choices = _merge(queues)
    if mode == "local" or not choices:
        return choices[:k]
    if mode == "protect":
        # Keep first available incumbent peak; prioritize peer-exclusive alternatives.
        keep = queues[0][:1]
        fresh = [[i for i in queue if i not in queues[0]] for queue in queues[1:]]
        return (keep + _merge(fresh + [queues[0][1:]]))[:k]
    lookup = {p.ordinal: p for p in panel.support}
    lo, hi = panel.binding.span
    tags = {}
    for i in choices:
        p = lookup[i]
        tags[i] = {("role", v.role) for v, order in zip(votes, queues) if i in order}
        tags[i].add(("run", p.group))
        tags[i].add(("bin", (p.pts-lo)*k//(hi-lo)))
    used, picks, counts = set(), [], {}
    order = {i: j for j, i in enumerate(choices)}
    while choices and len(picks) < k:
        if mode == "soft":
            # A finite queue-position penalty, not a veto. No comparable scores needed.
            chosen = min(choices, key=lambda i: order[i] + 2 * counts.get(lookup[i].group, 0))
        else:
            # Set coverage, no learned weights or score calibration.
            chosen = max(choices, key=lambda i: len(tags[i] - used))
        choices.remove(chosen)
        picks.append(chosen)
        used.update(tags[chosen])
        group = lookup[chosen].group
        counts[group] = counts.get(group, 0) + 1
    return picks
