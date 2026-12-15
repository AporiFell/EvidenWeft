"""Exact-address planning only. Inputs are pre-authorized (ordinal, integer PTS)."""
from bisect import bisect_left
from fractions import Fraction


def _validate(points, span, count):
    start, stop = span
    if not (type(start) is type(stop) is int and start < stop and type(count) is int and 0 < count <= 65536):
        raise ValueError("invalid sampling range or count")
    if any(type(i) is not int or type(p) is not int or i < 0 for i, p in points):
        raise ValueError("invalid address")
    if any(a >= b or x >= y for (a,x), (b,y) in zip(points,points[1:])):
        raise ValueError("ambiguous display order or duplicated PTS")
    return tuple((i,p) for i,p in points if start <= p < stop)


def equal(points, span, count):
    """Strict QCSF-1 first actual address per nonempty exact equal-time bin."""
    available = _validate(points, span, count)
    if count >= len(available):
        return available
    start, stop = span
    bins = {}
    for i, p in available:
        bins.setdefault((p - start) * count // (stop - start), (i,p))
    return tuple(bins.values())


def extend(points, span, previous, count, *, focus=()):
    """Retain prior addresses, add exact points to the widest remaining gaps.

    Optional ordered focus windows are supplied by a caller/locator and clipped
    to scope. First nonempty focus with a fresh point wins that slot. No
    candidate exclusion; only the support set of this new discovery call changes.
    """
    available = _validate(points, span, count)
    chosen = set(previous)
    if len(chosen) != len(previous) or len(chosen) > count or not chosen <= set(available):
        raise ValueError("stale addresses or narrower count: negotiate a new plan")
    if any(type(a) is not int or type(b) is not int or a >= b for a,b in focus):
        raise ValueError("invalid focus window")
    ticks = [p for _,p in available]
    while len(chosen) < min(count, len(available)):
        live = sorted(p for _,p in chosen)
        for a,b in (*focus, span):
            a,b = max(a,span[0]), min(b,span[1])
            if a >= b:
                continue
            edges = [a, *[p for p in live if a < p < b], b]
            windows = sorted(zip(edges,edges[1:]), key=lambda t: (t[0]-t[1], t[0]))
            candidate = None
            for lo,hi in windows:
                subset = available[bisect_left(ticks,lo):bisect_left(ticks,hi)]
                fresh = [x for x in subset if x not in chosen]
                if fresh:
                    candidate = min(fresh, key=lambda x: (abs(2*x[1]-lo-hi), x[1], x[0]))
                    break
            if candidate is not None:
                chosen.add(candidate)
                break
        else:
            raise RuntimeError("missing eligible address")
    return tuple(sorted(chosen))


def plan(method, points, span, levels, *, focus=()):
    """Nested policy is explicit opt-in, not a rewrite of strict request grids."""
    if not levels or any(type(n) is not int or not 0 < n <= 65536 for n in levels) or any(a>=b for a,b in zip(levels,levels[1:])):
        raise ValueError("levels must strictly increase")
    if method == "equal":
        return tuple(equal(points, span, n) for n in levels)
    if method not in {"nested", "incremental", "focused"}:
        raise ValueError("unknown grid method")
    first = equal(points, span, levels[0])
    final = equal(points, span, levels[-1]) if method == "nested" else points
    if method == "nested" and not set(first) <= set(final):
        raise ValueError("final equal grid not a superset; no silent rebase")
    result = [first]
    for n in levels[1:]:
        result.append(extend(final, span, result[-1], n, focus=focus if method=="focused" else ()))
    return tuple(result)


def gaps(support, span, time_base):
    """Gap lengths, including edges, as rational seconds, not coverage assertions."""
    start, stop = span
    num,den = time_base
    if not (type(num) is type(den) is int and num>0 and den>0):
        raise ValueError("non-positive time base")
    points = _validate(support, span, max(1,len(support)))
    if len(points)!=len(support):
        raise ValueError("points outside authorized span")
    ticks = [start, *(p for _,p in points), stop]
    return tuple(Fraction((b-a)*num,den) for a,b in zip(ticks,ticks[1:]))
