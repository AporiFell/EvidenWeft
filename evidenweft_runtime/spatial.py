"""Stage 18 spatial support domains (Stage 11 paired endpoints + Stage 12 SpatialStudy)."""

from collections import Counter
from math import hypot

import cv2
import numpy as np


def _spans(mask: np.ndarray) -> list[list[int]]:
    boundaries = np.diff(np.r_[0, mask.astype(np.int8).ravel(), 0])
    return [
        [int(a), int(b - a)]
        for a, b in zip(np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1), strict=True)
    ]


class SpatialStudy:
    """Measure pixel-support domains, edge-projected context, and pairwise overlap contrast."""

    def __init__(self, frames: list[dict]):
        self.frames = frames
        self.arms: dict[str, list[dict]] = {k: [] for k in ("B", "C", "E")}
        self.operations: Counter = Counter()
        self.unknown: Counter = Counter()

    def edge(self, crop: np.ndarray, aligned: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = cv2.Canny(crop, 48, 124) > 0
        b = cv2.Canny(np.uint8(np.clip(aligned[:, :, 0] * 255, 0, 255)), 48, 124) > 0
        kernel = np.ones((3, 3), np.uint8)
        shared = a & (cv2.dilate(np.uint8(b), kernel) > 0) & valid
        changed = ((a & (cv2.dilate(np.uint8(b), kernel) == 0)) | (b & (cv2.dilate(np.uint8(a), kernel) == 0))) & valid
        return shared, changed

    def __call__(self, i: int, j: int, target: int, root: str, parents: list[str], aligned: np.ndarray, difference: np.ndarray, valid: np.ndarray) -> None:
        from if16_research.common import COMPONENTS, RULES
        from if16_research.nominate import proposal

        local_rules = RULES["local"]
        min_pixels = COMPONENTS["min_component_pixels"]
        delta = COMPONENTS["delta"]

        self.operations["paired_direction"] += 1
        row = self.frames[target]
        h, w = difference.shape
        shape = [w, h]
        transform = [row["native_size"][0] / w, row["native_size"][1] / h]
        measure_domain = {
            "grid_size": shape,
            "native_size": row["native_size"],
            "native_scale_xy": transform,
            "coordinate_convention": "analysis pixel centers mapped to unrotated source",
            "target_pts": row["pts"],
            "reference_pts": self.frames[j if target == i else i]["pts"],
            "time_base": row["time_base"],
            "domain_kind": "phase_aligned_raster_overlap",
            "fit_quality_scope": "whole frame translation passed existing response and displacement tests",
        }

        def publish(arm: str, dim: str, role: str, domain: dict, strength: float, bbox: list[int] | None = None) -> None:
            entry = proposal(
                dim,
                role,
                target,
                [root],
                "stage12_independent_measurement",
                parents,
                strength,
                bbox,
                measurement=measure_domain | domain,
                physical_relation=None,
            )
            entry["frame_id"] = row["frame_id"]
            self.arms[arm].append(entry)

        mask = (difference >= delta) & valid
        fraction = float(mask.mean())
        mean = float(difference[valid].mean())
        if mean >= delta:
            publish(
                "E",
                "D2",
                "whole_valid_overlap_pair_contrast",
                {"kind": "valid_overlap_mean_difference", "overlap_pixels": int(valid.sum())},
                mean,
            )
        if fraction > COMPONENTS["max_component_area_fraction"]:
            self.unknown["global_fraction_local_attribution_unsupported"] += 1
            return
        if not mask.any():
            self.unknown["no_threshold_pixels"] += 1
            return
        self.operations["component_label"] += 1
        n, ids, stats, centers = cv2.connectedComponentsWithStats(np.uint8(mask), 8)
        components = [k for k in range(1, n) if stats[k, 4] >= min_pixels]
        if not components:
            self.unknown["insufficient_component_pixels"] += 1
        shared, changed = self.edge(row["gray"], aligned, valid)
        self.operations["paired_edge_pass"] += 1
        yy, xx = np.nonzero(shared & ~mask)
        for k in components:
            x, y, rw, rh, count = map(int, stats[k])
            support = ids[y : y + rh, x : x + rw] == k
            strength = float(difference[y : y + rh, x : x + rw][support].mean())
            box = [x, y, rw, rh]
            pixel_region = {"kind": "connected_difference_pixel_support", "pixels": count}
            publish("B", "D2", "measured_local_contrast_support", pixel_region, strength, box)
            self.arms["C"].append(
                self.arms["B"][-1]
                | {
                    "applicable_region": None,
                    "measurement": measure_domain
                    | pixel_region
                    | {
                        "mask_offset_xy": [x, y],
                        "mask_size": [rw, rh],
                        "mask_runs_row_major": _spans(support),
                    },
                }
            )
            cx, cy = centers[k]
            near = ((xx < x - 3) | (xx >= x + rw + 3) | (yy < y - 3) | (yy >= y + rh + 3)) & (
                np.hypot(xx - cx, yy - cy) <= local_rules["context_edge_distance_px"]
            )
            if near.any():
                dists = np.hypot(xx[near] - cx, yy[near] - cy)
                at = int(dists.argmin())
                domain = {
                    "kind": "common_edge_to_measured_support",
                    "support_origin_grid_xy": [cx, cy],
                    "edge_grid_xy": [int(xx[near][at]), int(yy[near][at])],
                    "grid_distance_px": float(dists[at]),
                }
                publish("B", "D3", "projected_support_to_common_edge", domain, strength, box)
                publish("C", "D3", "projected_support_to_common_edge", domain, strength)
        vanished_edges = changed & mask
        if int(vanished_edges.sum()) >= min_pixels:
            publish(
                "C",
                "D2",
                "paired_edge_change_support",
                {
                    "kind": "thresholded_edge_change_pixels",
                    "mask_runs_row_major": _spans(vanished_edges),
                    "mask_size": shape,
                    "mask_offset_xy": [0, 0],
                    "pixels": int(vanished_edges.sum()),
                },
                mean,
            )
        near_change = cv2.dilate(np.uint8(mask), np.ones((7, 7), np.uint8)) > 0
        near_y, near_x = np.nonzero(shared & near_change & ~mask)
        if len(near_x) >= min_pixels:
            bins = {}
            for px, py in zip(near_x, near_y, strict=True):
                bins.setdefault((int(px) // 8, int(py) // 8), [int(px), int(py)])
            pts = list(bins.values())
            if len(pts) >= 3 and hypot(np.ptp(np.asarray(pts)[:, 0]), np.ptp(np.asarray(pts)[:, 1])) >= 8:
                publish(
                    "C",
                    "D3",
                    "paired_context_point_support",
                    {"kind": "projected_point_group_near_change", "points_grid_xy": pts, "matched_edge_pixel_count": len(near_x)},
                    mean,
                )


def paired_endpoints(
    fs: list[dict],
    source: dict,
    enabled: tuple[str, ...] = ("D2", "D3"),
    *,
    measure: SpatialStudy | None = None,
) -> tuple[dict, list[dict]]:
    """Research comparison over the existing candidate pool, independent of scene or identity decisions."""
    from if16_research.common import COMPONENTS, RULES, frame_key
    from if16_research.nominate import proposal, regions, register

    cfg = RULES["local"]
    h, w = fs[0]["gray"].shape
    taper = cv2.createHanningWindow((w, h), cv2.CV_32F)
    photos = [cv2.cvtColor(f["rgb"], cv2.COLOR_BGR2YCrCb).astype(np.float32) / 255 for f in fs]
    keys = [frame_key(source, f) for f in fs]
    result: dict[str, list[dict]] = {"D2": [], "D3": []}
    trace: list[dict] = []
    ones = np.ones((h, w), np.float32)
    for lag in (1, cfg["neighbor_offset"]):
        for i in range(len(fs) - lag):
            j = i + lag
            if fs[j]["t"] - fs[i]["t"] > cfg["nearby_seconds"] + 1e-7:
                continue
            parents = [keys[i], keys[j]]
            root = f"{keys[i]}|{keys[j]}:stage11_direct_comparison"
            row = {"pts": [fs[i]["pts"], fs[j]["pts"]], "roots": parents}
            if min(fs[i]["sharpness"], fs[j]["sharpness"]) < 8:
                trace.append(row | {"state": "quality_abstention"})
                continue
            forward = register(fs[i]["gray"], fs[j]["gray"], taper, cfg["max_registration_px"], cfg)
            if forward is None:
                trace.append(row | {"state": "registration_abstention"})
                continue
            for left, right, warp in ((i, j, forward), (j, i, cv2.invertAffineTransform(forward))):
                aligned = cv2.warpAffine(photos[left], warp, (w, h))
                overlap = cv2.warpAffine(ones, warp, (w, h)) > 0.999
                signed = photos[right] - aligned
                offsets = np.median(signed[overlap], axis=0)
                raw = np.max(np.abs(signed), axis=2)
                local = np.max(np.abs(signed - offsets), axis=2)
                local[~overlap] = 0
                if measure is not None:
                    measure(i, j, right, root, parents, aligned, local, overlap)
                candidates, state = regions(local, cfg)
                trace.append(
                    row
                    | {
                        "state": state,
                        "target_pts": fs[right]["pts"],
                        "comparison_root": root,
                        "overlap_pixels": int(overlap.sum()),
                        "reference_offset": offsets.tolist(),
                        "uncompensated_mad": float(raw[overlap].mean()),
                        "compensated_mad": float(local[overlap].mean()),
                        "above_threshold_pixels": int((local >= COMPONENTS["delta"]).sum()),
                        "candidate_boxes": [c["bbox"] for c in candidates],
                    }
                )
                if not candidates:
                    continue
                edge = cv2.Canny(fs[right]["gray"], 48, 124) > 0
                peer_edge = cv2.Canny(np.uint8(np.clip(aligned[:, :, 0] * 255, 0, 255)), 48, 124) > 0
                repeat = edge & (cv2.dilate(np.uint8(peer_edge), np.ones((3, 3), np.uint8)) > 0)
                yy, xx = np.nonzero(repeat & overlap)
                for candidate in candidates:
                    box = candidate["bbox"]
                    if "D2" in enabled:
                        result["D2"].append(
                            proposal(
                                "D2",
                                "direct_local_state_endpoint",
                                right,
                                [root],
                                "stage11_registered_pair",
                                parents,
                                candidate["local_strength"],
                                box,
                                bbox_side="destination",
                                warning="Observed pairwise image contrast. Cause and intermediate state remain open.",
                            )
                        )
                    if "D3" not in enabled:
                        continue
                    x, y, bw, bh = box
                    cx, cy = candidate["center"]
                    use = (
                        ((xx < x - 3) | (xx >= x + bw + 3) | (yy < y - 3) | (yy >= y + bh + 3))
                        & (np.hypot(xx - cx, yy - cy) <= cfg["context_edge_distance_px"])
                        & (local[yy, xx] < COMPONENTS["delta"])
                    )
                    xs, ys = xx[use], yy[use]
                    if not len(xs):
                        continue
                    k = int(np.argmin(np.hypot(xs - cx, ys - cy)))
                    result["D3"].append(
                        proposal(
                            "D3",
                            "state_footprint_to_common_projected_edge",
                            right,
                            [root],
                            "stage11_registered_pair",
                            parents,
                            candidate["local_strength"],
                            box,
                            context_edge_xy=[int(xs[k]), int(ys[k])],
                            distance_px=float(np.hypot(xs[k] - cx, ys[k] - cy)),
                            physical_relation=None,
                            warning="Image-plane reference only. No identity, contact or causal claim.",
                        )
                    )
    for rows in result.values():
        for row in rows:
            row["frame_id"] = keys[row["sample"]]
    return result, trace
