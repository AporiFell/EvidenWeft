"""VR-ARCH-003. One physical read set per authorized partial projection batch.

The optional index is a trusted, independently generated sequential witness.
Its checksum detects damage, not malicious replacement. Without it use the
original ordinal decoder. No metadata here confers feature coverage.
"""
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryFile
from time import perf_counter_ns as now

import numpy as np

from .clock import digest, raster_stream


def load_index(source, clock, size, path):
    data = Path(path).read_bytes()
    if sha256(data[32:]).digest() != data[:32]:
        raise ValueError("checksum")
    doc = json.loads(data[32:])
    pts = [row["pts"] for row in clock]
    if (doc["schema"] != "sequential-rgb-v1" or doc["format"] != "rgb24"
            or doc["source"] != source["sha256"] or doc["time_base"] != source["time_base"]
            or doc["size"] != list(size) or doc["pts"] != pts or len(doc["rgb"]) != len(pts)
            or any(r["frame"] != i for i, r in enumerate(clock))
            or any(v <= u for u, v in zip(pts, pts[1:])) or max(map(abs, pts)) >= 2**53
            or not doc["keys"] or doc["keys"] != sorted(set(doc["keys"]))
            or any(type(k) is not int or k < 0 or k >= len(pts) for k in doc["keys"])
            or not isinstance(doc.get("version"), str) or doc["decoder"] != digest(shutil.which("ffmpeg"))):
        raise ValueError("identity")
    return doc


def predecessor(index, ordinal):
    keys = index["keys"]
    n = bisect_right(keys, ordinal)
    return keys[n-1] if n else 0


def partition(index, targets, mode):
    """Fixed policies first. Bound selection expressions and seek result buffering."""
    groups = []
    for i in targets:
        if not groups or len(groups[-1]) >= 256 or (mode == "G" and i-groups[-1][-1] > 48):
            groups.append([])
        groups[-1].append(i)
    return groups


def adaptive(index, targets):
    """Shortest path on ordered misses. Costs are in equivalent decoded frames."""
    if not targets:
        return [], 0
    n = len(targets)
    keys = [predecessor(index, i) for i in targets]
    costs = [0.0] + [float("inf")]*n
    links = [None]*(n+1)
    for stop, end in enumerate(targets, 1):
        # Canonical ordinal prefix, including a dense group too large to buffer.
        costs[stop] = 148 + end + 1
        links[stop] = (0, 0)
        for start in range(max(0, stop-256), stop):
            key = keys[start]
            if not key or index["pts"][key] <= 0:
                continue
            score = costs[start] + 148 + end-key+1 + 37 + 0.3*(stop-start)
            if score < costs[stop]:
                costs[stop] = score
                links[stop] = (start, key)
    plan = []
    stop = n
    while stop:
        start, key = links[stop]
        plan.append((key, targets[start:stop]))
        stop = start
    return plan[::-1], costs[n]


def expression(pts, indices):
    pieces = []
    first = last = indices[0]
    for i in [*indices[1:], None]:
        if i != last+1:
            pieces.append(f"between(pts\\,{pts[first]}\\,{pts[last]})")
            first = i
        last = i
    return "+".join(pieces)


def seek(video, size, index, key, indices, event):
    """Require exact presentation stamps *and* canonical RGB before any publication."""
    pts, tb = index["pts"], index["time_base"]
    w, h = size
    # Round down to a microsecond. The seek is only a hint to the demuxer.
    micros = int(Fraction(tb)*pts[key]*1_000_000)
    select = expression(pts, indices)
    args = ["ffmpeg", "-nostats", "-xerror", "-ss", f"{micros}us",
            "-seek_timestamp", "1", "-copyts", "-threads", "1", "-filter_threads", "1",
            "-noautorotate", "-i", str(video), "-map", "0:v:0", "-vf",
            f"select={select},scale={w}:{h},format=rgb24,showinfo=checksum=0",
            "-fps_mode", "passthrough", "-frames:v", str(len(indices)), "-f", "rawvideo", "-"]
    frames = []
    rgb_ok = True
    with TemporaryFile() as log:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as proc:
            try:
                for i in indices:
                    raw = proc.stdout.read(3*w*h)
                    if len(raw) != 3*w*h:
                        raise ValueError("short_output")
                    started = now()
                    if sha256(raw).hexdigest() != index["rgb"][i]:
                        rgb_ok = False
                    frames.append(np.frombuffer(raw, np.uint8).reshape(h, w, 3))
                    event["verify_ns"] += now()-started
                if proc.stdout.read(1) or proc.wait():
                    raise ValueError("termination")
            finally:
                if proc.poll() is None:
                    proc.kill()
        log.seek(0)
        info = log.read().decode(errors="replace")
    started = now()
    if not rgb_ok:
        raise ValueError("rgb")
    if [line for line in info.splitlines() if line.startswith("ffmpeg version ")] != [index["version"]]:
        raise ValueError("version")
    stamps = [int(x) for x in re.findall(r" n:\s*\d+ pts:\s*(-?\d+)", info)]
    if re.findall(r"config in time_base: (\d+/\d+)", info) != [tb] or stamps != [pts[i] for i in indices]:
        raise ValueError("clock")
    event.update(verified_pts=stamps, time_base=tb)
    event["verify_ns"] += now()-started
    return frames


class Physical:
    def __init__(self, source, clock, size, windows):
        self.trace = dict(mode=os.environ.get("EW_DECODE_PLAN", "C"), conversion_ns=0,
                          distribute_ns=0, segments=[], windows=windows, source=source["sha256"])
        self.source, self.clock, self.size = source, clock, size

    def decode(self, video, size, count, *, pix_fmt, ordinals):
        trace = self.trace
        start = now()
        index = None
        if trace["mode"] in ("D", "G", "E"):
            try:
                index = load_index(self.source, self.clock, size, os.getenv("EW_RGB_INDEX", ""))
            except (ValueError, OSError, KeyError, TypeError, IndexError):
                trace["index_fallback"] = "missing_invalid_or_incompatible"
        if index is None:
            groups = [(0, ordinals)]
        elif trace["mode"] == "E":
            groups, trace["score"] = adaptive(index, ordinals)
        else:
            groups = [(predecessor(index, g[0]), g) for g in partition(index, ordinals, trace["mode"])]
        trace["planning_ns"] = now()-start
        for key, group in groups:
            event = dict(targets=group, key=key, verify_ns=0, route="ordinal")
            trace["segments"].append(event)
            if key and index["pts"][key] > 0:
                tick = now()
                try:
                    result = seek(video, size, index, key, group, event)
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    event.update(rejected=str(exc) if isinstance(exc, ValueError) else type(exc).__name__,
                                 rejected_ns=now()-tick)
                else:
                    event.update(route="seek", seek_ns=now()-tick)
                    yield from result
                    continue
            tick = now()
            yield from raster_stream(video, size, len(group), pix_fmt=pix_fmt, ordinals=group)
            event["sequential_ns"] = now()-tick

    def finish(self, window, ordinals, consume):
        tick = now()
        wanted = set(ordinals)
        audit = {k: [i for i in seq if i in wanted] for k, seq in self.trace["audit"].items()}
        rasters = {i: self.frames[i] for i in ordinals}
        self.trace["distribute_ns"] += now()-tick
        return consume(rasters, audit, self.trace)


def dispatch(video, source, clock, size, storage, pool, batch):
    from .demand import read_rasters
    tick = now()
    windows = {w: job[0] for w, job in batch.items()}
    targets = sorted({i for seq in windows.values() for i in seq})
    plan = Physical(source, clock, size, windows)
    audit = {}
    plan.trace.update(audit=audit, union_ns=now()-tick)
    plan.frames, _ = read_rasters(video, size, targets, storage/"rasters", pix_fmt="rgb24",
                                  shared_pool=pool, audit=audit, decoder=plan.decode,
                                  fallback_dirs=(storage/"catalogue-pixels", storage/"relation"/"raster"))
    return plan
