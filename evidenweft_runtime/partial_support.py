"""VR-ARCH-002. Source-bound partial feature nodes, never dimension receipts."""
from collections import Counter
from hashlib import sha256
import json
import os
from time import perf_counter_ns as now
from types import SimpleNamespace
import zlib

import cv2

from . import registered_support
from .demand import read_rasters, write_bytes_atomic
from .window_features import WindowFeatures


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def expand(indices, n, radius):
    return {j for i in indices for j in range(max(0, i-radius), min(n, i+radius+1))}


def closure(times, targets, dimensions, cfg):
    """Union of the exact consumers' read sets. Also accepts disjoint targets."""
    centers, pairs = set(targets), set()
    if set(dimensions) & {"D1", "D3"}:
        for i in targets:
            centers.update(j for j in range(max(0, i-8), min(len(times), i+9))
                           if abs(times[j]-times[i]) <= cfg["nearby_seconds"])
    if "D5" in dimensions:
        pairs = {i for i in targets if i}
        # Closest target suffices. Use the vendor subtraction, not rounded PTS offsets.
        ordered = sorted(targets)
        k = 0
        for j, t in enumerate(times):
            while k < len(ordered) and ordered[k] < j:
                k += 1
            if any(abs(t-times[i]) <= cfg["bracket_max_s"] for i in ordered[max(0, k-1):k+1]):
                centers.add(j)
    support = expand(centers, len(times), cfg["neighbor_offset"]) | pairs | {i-1 for i in pairs}
    return centers, pairs, support


def _load(path, identity, trace):
    if path is not None:
        try:
            blob = path.read_bytes()
            trace["memo_bytes_read"] = len(blob)
            if sha256(blob[32:]).digest() != blob[:32]:
                raise ValueError("bad checksum")
            key, fg, edges = json.loads(zlib.decompress(blob[32:]))
            if key != identity:
                raise ValueError("wrong node context")
            return ({int(i): r for i, r in fg.items()}, {int(i): r for i, r in edges.items()})
        except FileNotFoundError:
            pass
        except (ValueError, zlib.error, TypeError, AttributeError):
            trace["invalid_memo"] = True
    return {}, {}


def _save(path, identity, fg, edges, trace):
    started = now()
    data = json.dumps([identity, fg, edges], separators=(",", ":"), allow_nan=False).encode()
    body = zlib.compress(data, 1)
    write_bytes_atomic(path, sha256(body).digest()+body)
    trace.update(memo_write_ns=now()-started, memo_bytes_written=len(body)+32)


def _namespace(storage, window, keys, times, cfg, components, size):
    identity = digest(["partial-v1", "global-rgb24", window, keys, times, cfg, components, size])
    path = storage / "partial-v1" / (identity+".bin") if os.environ.get("EVIDENWEFT_PARTIAL_REUSE") != "0" else None
    return identity, path


def complete_motion(storage, window, source, local, size, compute, counts):
    """Full motion feature miss only. Construct every edge in the vendor's order."""
    from if16_research import nominate as engine

    if not (storage/"partial-v1").is_dir() or not registered_support.compatible(engine.__file__):
        return compute()
    identity, path = _namespace(storage, window, [engine.frame_key(source, f) for f in local],
                                [f["t"] for f in local], engine.RULES["local"], engine.COMPONENTS, size)
    _, edges = _load(path, identity, {})
    if not edges:
        return compute()
    metrics = {}
    params = engine.Parameters()
    for i in range(1, len(local)):
        if i in edges:
            metrics[i] = edges[i][2]
            counts["motion_edges_reused_on_full_miss"] += 1
        else:
            metrics[i] = engine.pair_metrics(local[i-1]["gray"], local[i]["gray"], params)
            counts["motion_edges_completed_on_full_miss"] += 1
    return metrics


def project(video, source, frames, window, bounds, dimensions, storage, size, pool, encoding, telemetry):
    """Return only the requested slice, or None to retain the complete feature path."""
    from if16_research import nominate as engine
    from p1.core import quality

    start = now()
    cfg = engine.RULES["local"]
    keys = [engine.frame_key(source, f) for f in frames]
    times = [f["t"] for f in frames]
    n = len(frames)
    targets = {i for i, f in enumerate(frames) if bounds[0] <= f["pts"] <= bounds[1]}
    centers, pairs, support = closure(times, targets, dimensions, cfg)
    planned = now()
    # The enclosing product cache already includes runtime, vendor and decoder hashes.
    identity, path = _namespace(storage, window, keys, times, cfg, engine.COMPONENTS, size)
    if len(targets) == n and (path is None or not path.exists()):
        return None

    trace = dict(window=window, context=identity, dimensions=dimensions, count=n,
                 first_source_frame=frames[0]["source_frame"], target=sorted(targets),
                 unknown=sorted(set(range(n))-targets), centers=sorted(centers),
                 pairs=sorted(pairs), support=sorted(support), closure_ns=planned-start)
    fg, edges = _load(path, identity, trace)
    trace.update(center_hits=len(centers & fg.keys()), pair_hits=len(pairs & edges.keys()))
    # Full features can serve a new dimension even without a nomination receipt.
    full = WindowFeatures(storage, window, frames, size, encoding, telemetry)

    def existing(name):
        file = full.prefix.with_name(f"{full.prefix.name}-{name}.{encoding}")
        try:
            return full.read(file, name, now())
        except (FileNotFoundError, ValueError, zlib.error):
            return None

    missing = centers - fg.keys()
    inherited = existing("foreground") if missing else None
    if inherited is not None:
        trace["full_center_hits"] = len(missing)
        missing.clear()
    need_edges = pairs - edges.keys()
    motion = existing("motion") if need_edges else None
    # Legacy motion lacks endpoint quality. Read those pixels even on a metric hit.
    reads = expand(missing, n, cfg["neighbor_offset"]) | need_edges | {i-1 for i in need_edges}
    assert reads <= support
    trace.update(new_centers=sorted(missing), new_pairs=sorted(need_edges) if motion is None else [],
                 full_metric_hits=len(need_edges) if motion is not None else 0,
                 reads=sorted(reads), plan_ns=now()-start)
    ordinals = [frames[i]["source_frame"] for i in sorted(reads)]
    trace["source_ordinals"] = {}
    rasters, emitted = read_rasters(video, size, ordinals, storage/"rasters", pix_fmt="rgb24",
                                    shared_pool=pool, audit=trace["source_ordinals"],
                                    fallback_dirs=(storage/"catalogue-pixels",
                                                   storage/"relation"/"raster"))
    trace["emitted"] = emitted
    local = [dict(f) for f in frames]
    for i in reads:
        bgr = cv2.cvtColor(rasters[frames[i]["source_frame"]], cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        local[i].update(rgb=bgr, gray=gray, **quality(gray))

    stats = Counter()
    if missing:
        for row in registered_support.foreground(local, keys, cfg, stats, centers=missing):
            fg[row["i"]] = row
    params = engine.Parameters()
    for i in sorted(need_edges):
        a, b = local[i-1:i+1]
        metric = motion[i] if motion is not None else engine.pair_metrics(a["gray"], b["gray"], params)
        edges[i] = [a["sharpness"], b["sharpness"], metric]
    if path is not None and (missing or need_edges):
        _save(path, identity, fg, edges, trace)

    # Keep original indices. Missing positions cannot participate in a retained reason.
    rows = [{"i": i, "candidates": [], "comparisons": []} for i in range(n)]
    for i in centers:
        rows[i] = fg[i] if i in fg else inherited[i]
    metrics = {}
    for i in sorted(pairs):
        left, right, metrics[i] = edges[i]
        local[i-1]["sharpness"], local[i]["sharpness"] = left, right
    # The pinned pair consumer reads only shape here. No invented image pixels.
    local[0].setdefault("gray", SimpleNamespace(shape=(size[1], size[0])))
    features = {"foreground": rows, "motion": metrics}
    values, _, _ = engine.nominate(local, source, requested=dimensions,
                                    feature=lambda name, compute: features[name])
    reasons = {d: [r for r in values[d] if r["sample"] in targets] for d in dimensions}
    trace.update(work=dict(stats), center_states=[rows[i]["state"] for i in sorted(centers)],
                 states=dict(Counter(rows[i]["state"] for i in centers)),
                 node_digest=digest([[rows[i] for i in sorted(centers)], [edges[i] for i in sorted(pairs)]]),
                 roots=sorted({root for v in reasons.values() for r in v for root in r["evidence_root_ids"]}))
    return reasons, trace
