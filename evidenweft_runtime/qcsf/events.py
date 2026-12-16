"""Optional QCSF-2 nomination layer, not an observation or a truth decision."""
from statistics import median

import numpy as np


def _segments(field, vectors, breaks, mode):
    samples = field['samples']
    ids = [s['ordinal'] for s in samples]
    for key in ('request_sha256', 'scorer_sha256'):
        if getattr(vectors, key, None) != field[key]:
            raise ValueError('unbound visual features: ' + key)
    if set(ids) != vectors.keys():
        raise ValueError('support mismatch')
    x = np.stack([vectors[i] for i in ids])
    if x.ndim != 2 or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4):
        raise ValueError('expected finite unit vectors')
    edges = set()
    if breaks is not None:
        if any(breaks[k] != field[k] for k in ('request_sha256', 'scorer_sha256')):
            raise ValueError('unbound relation hints')
        edges = {tuple(pair) for pair in breaks['pairs']}
        if not edges.issubset(zip(ids, ids[1:])):
            raise ValueError('relation boundary outside sampled edges')
    pts = [s['pts'] for s in samples]
    step = median([b-a for a, b in zip(pts, pts[1:])] or [1])
    jump = np.maximum(0, 1 - np.einsum('ij,ij->i', x[:-1], x[1:]))
    starts = [0]
    for i, d in enumerate(jump, 1):
        if (pts[i] - pts[i-1] > 3*step or d > .10 or
                (mode != 'adjacent' and x[starts[-1]] @ x[i] < .85) or
                (ids[i-1], ids[i]) in edges):
            starts.append(i)
    end = starts[1:] + [len(samples)]
    sizes = np.subtract(end, starts)
    groups = np.repeat(np.arange(len(starts)), sizes)
    spans = [[pts[a], pts[b-1]] for a, b in zip(starts, end)]
    # Prefer visually distinct, briefly supported runs, not necessarily short real events.
    borders = np.r_[0., jump, 0.]
    contrast = np.maximum(borders[starts], borders[end])
    bonus = .012 * np.minimum(contrast / .25, 1.) / np.sqrt(sizes)
    return groups, spans, bonus[groups]


def nominate(field, vectors, k=3, mode='fusion', *, breaks=None):
    """Given a trusted Session field + bound vectors, return proposals by query.

    event_span: closed hull of sampled PTS, *not* a dense observation.
    breaks: optional request/scorer-bound adjacent ordinal pairs with relation changes.
    Caller must enforce k <= the original output budget.
    """
    if type(k) is not int or not 1 <= k <= 256:
        raise ValueError('bad per-query cap')
    if mode not in {'topk', 'time', 'adjacent', 'event', 'fusion'}:
        raise ValueError('bad mode')
    samples = field.get('samples', [])
    if not samples:
        return {}
    ids = [s['ordinal'] for s in samples]
    pts = [s['pts'] for s in samples]
    if any(a >= b for seq in (ids, pts) for a, b in zip(seq, seq[1:])):
        raise ValueError('unordered or duplicated support')
    n = len(samples)
    k = min(k, n)
    segmented = mode in ('adjacent', 'event', 'fusion')
    if segmented:
        group, spans, bonus = _segments(field, vectors, breaks, mode)
    t = np.array([p-pts[0] for p in pts], dtype=float) / max(1, pts[-1] - pts[0])
    output = {}
    for q in field['distributions']:
        match = [s['matches'][q] for s in samples]
        score = np.array([m['cosine'] for m in match], dtype=float)
        if mode == 'fusion':
            margins = [min((m[r]['delta'] for r in ('object_rival', 'hypothesis_rival')
                            if m.get(r)), default=0.) for m in match]
            score += bonus + .15 * np.clip(margins, -.06, .06)
        if mode == 'topk':
            chosen = np.argsort(-score, kind='stable')[:k].tolist()
        elif mode == 'time':
            # One distinct nearest sampled point per equal-time cell, in order.
            chosen = []
            lo = 0
            for j in range(k):
                hi = n - (k - j) + 1
                i = lo + int(np.argmin(abs(t[lo:hi] - (j+.5)/k)))
                chosen.append(i)
                lo = i + 1
        else:
            chosen = []
            available = np.ones(n, dtype=bool)
            unused = np.ones(len(spans), dtype=bool)
            nearest = np.zeros(n)
            for _ in range(k):
                valid = available & unused[group] if unused.any() else available
                merit = score + .012 * np.minimum(1., nearest*k) if mode == 'fusion' else score
                i = int(np.argmax(np.where(valid, merit, -np.inf)))
                available[i] = False
                unused[group[i]] = False
                if mode == 'fusion':
                    distance = np.abs(t - t[i])
                    nearest = np.minimum(nearest, distance) if chosen else distance
                chosen.append(i)
        output[q] = [dict(ordinal=ids[i], pts=pts[i], low=match[i]['low'],
                          cosine=match[i]['cosine'], proposal_only=True,
                          event_span=spans[group[i]] if segmented else None,
                          between_pts='unknown', request_sha256=field['request_sha256'],
                          scorer_sha256=field['scorer_sha256']) for i in chosen]
    return output
