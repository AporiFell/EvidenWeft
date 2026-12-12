"""VR-ARCH-001. Exact global foreground for the CP04 nomination protocol.

Adapted from dsh-visureach 6466eebe, vendor/P2_24/if16_research/nominate.py
(Apache-2.0). Only the global window feature resolver calls this implementation.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def compatible(engine_file):
    # The consumer assumes specific dependencies of object_observations and
    # the pure-translation contract of register. Fall back for other vendors.
    digest = sha256(Path(engine_file).read_bytes()).hexdigest()
    return (digest == "41d19867122032414396da53e55817268c88730a07caad2b6cab01b06d759ec6"
            and cv2.__version__ == "5.0.0" and np.__version__ == "2.5.5")


def _quartet(a, b, c, d):
    lo1, hi1 = np.minimum(a, b), np.maximum(a, b)
    lo2, hi2 = np.minimum(c, d), np.maximum(c, d)
    x, y = np.maximum(lo1, lo2), np.minimum(hi1, hi2)
    return np.minimum(lo1, lo2), np.minimum(x, y), np.maximum(x, y), np.maximum(hi1, hi2)


def _background(images):
    """Internal domain only: finite nonnegative float32 from uint8 and linear interpolation."""
    if len(images) != 8:
        return np.median(np.stack(images), axis=0)
    a = _quartet(*images[:4])
    b = _quartet(*images[4:])
    # In the bitonic split each low is <= every high. Only the two
    # boundary ranks are live, never the order within either half.
    left, right = np.minimum(a[0], b[3]), np.maximum(a[0], b[3])
    for i in (1, 2, 3):
        np.maximum(left, np.minimum(a[i], b[3-i]), out=left)
        np.minimum(right, np.maximum(a[i], b[3-i]), out=right)
    return (left + right) * np.float32(0.5)


def _validity(w, h, matrices):
    """Intersect all translated rectangles using four 1D extremal supports.

    LINEAR on an all-ones plane with zero border has weight one exactly
    when both axes have full support. One missing 1/32 axis tap already
    fails .999. Use the original sampler to handle rounding at borders.
    """
    dx = [m[0, 2] for m in matrices]
    dy = [m[1, 2] for m in matrices]
    x = np.ones((1, w), np.float32)
    y = np.ones((h, 1), np.float32)

    def along_x(t):
        return cv2.warpAffine(x, np.float32([[1, 0, t], [0, 1, 0]]), (w, 1)) > .999

    def along_y(t):
        return cv2.warpAffine(y, np.float32([[1, 0, 0], [0, 1, t]]), (1, h)) > .999

    return (along_x(min(dx)) & along_x(max(dx))) & (along_y(min(dy)) & along_y(max(dy)))


def _context(bg, candidates, pad):
    if not candidates:
        return
    h, w = bg.shape[:2]
    stable = np.uint8(np.clip(bg[:, :, 0] * 255, 0, 255))
    edges = cv2.Canny(stable, 48, 124) > 0
    for c in candidates:
        x, y, rw, rh = c["bbox"]
        x0, y0 = max(0, x-pad), max(0, y-pad)
        ys, xs = np.nonzero(edges[y0:min(h, y+rh+pad), x0:min(w, x+rw+pad)])
        xx, yy = xs+x0, ys+y0
        external = (xx < x-3) | (xx >= x+rw+3) | (yy < y-3) | (yy >= y+rh+3)
        if external.any():
            cx, cy = c["center"]
            ds = np.hypot(xx[external]-cx, yy[external]-cy)
            nearest = int(np.argmin(ds))
            if ds[nearest] <= pad:
                c.update(context_edge_xy=[int(xx[external][nearest]), int(yy[external][nearest])],
                         context_image_distance=float(ds[nearest]))


def foreground(fs, keys, cfg, stats, *, centers=None):
    from if16_research.nominate import register, regions

    h, w = fs[0 if centers is None else min(centers)]["gray"].shape
    taper = cv2.createHanningWindow((w, h), cv2.CV_32F)
    radius = cfg["neighbor_offset"]
    colors = {}

    def color(j):
        if j not in colors:
            colors[j] = cv2.cvtColor(fs[j]["rgb"], cv2.COLOR_BGR2YCrCb).astype(np.float32) / 255
            stats["color_nodes"] += 1
            stats["peak_colors"] = max(stats["peak_colors"], len(colors))
        return colors[j]

    out = []
    for i, f in enumerate(fs):
        colors.pop(i-radius-1, None)
        if centers is not None and i not in centers:
            continue
        row = {"i": i, "state": "quality_abstention", "candidates": [], "comparisons": []}
        if f["sharpness"] < 8:
            out.append(row)
            continue
        accepted = []
        for j in range(max(0, i-radius), min(len(fs), i+radius+1)):
            if i == j:
                continue
            stats["directed"] += 1
            warp = register(fs[j]["gray"], f["gray"], taper, cfg["max_registration_px"], cfg)
            if warp is not None:
                accepted.append((j, warp))
                row["comparisons"].append({"frame_id": keys[j], "sample": j, "matrix": warp.tolist()})
        root = f"{keys[i]}:registered_neighborhood"
        if len(accepted) < cfg["minimum_comparisons"]:
            out.append({"i": i, "state": "registration_abstention", "candidates": [],
                        "comparisons": row["comparisons"], "root": root})
            continue

        stats["color_warps"] += len(accepted)
        stats["mask_output_pixels"] += 2 * (w+h)
        stats["rank8" if len(accepted) == 8 else "generic"] += 1
        valid = _validity(w, h, [m for _, m in accepted])
        bg = _background([cv2.warpAffine(color(j), m, (w, h), borderMode=cv2.BORDER_REPLICATE)
                          for j, m in accepted])
        residual = np.max(np.abs(color(i)-bg), axis=2)
        residual[~valid] = 0
        candidates, state = regions(residual, cfg)
        stats["edge_maps"] += bool(candidates)
        _context(bg, candidates, cfg["context_edge_distance_px"])
        out.append({"i": i, "state": state, "root": root,
                    "comparisons": row["comparisons"], "candidates": candidates})
    return out
