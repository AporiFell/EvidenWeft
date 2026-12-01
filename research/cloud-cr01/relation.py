"""Stage 12 multi-lag support and an experimental scoped point-pair query."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np

from fixture import save

RULE_VERSION = 1


def decode(video, stream, rows):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-xerror', '-threads', '1',
                                   '-noautorotate', '-i', str(video), '-map', '0:v:0',
                                   '-fps_mode', 'passthrough', '-pix_fmt', 'bgr24',
                                   '-f', 'rawvideo', '-'])
    pixels = np.frombuffer(raw, np.uint8).reshape(-1, stream['height'], stream['width'], 3)
    if len(pixels) != len(rows):
        raise ValueError('Decoded raster count differs from source clock')
    return pixels


def fit_point_support(a, b):
    # Short-lived point correspondences in two source frames. Forward/backward
    # consistency and global translation subtraction precede pair measurements.
    corners = cv2.goodFeaturesToTrack(a, 240, .012, 4)
    if corners is None or len(corners) < 8:
        return 'insufficient_texture', []
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None, winSize=(15, 15), maxLevel=2)
    restored, back, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, winSize=(15, 15), maxLevel=2)
    accept = (ok[:, 0] == 1) & (back[:, 0] == 1) & (np.linalg.norm(restored[:, 0]-corners[:, 0], axis=1) < .75)
    start, end = corners[accept, 0], moved[accept, 0]
    if len(start) < 8:
        return 'correspondence_abstention', []
    translation = np.median(end - start, axis=0)
    residual = np.linalg.norm(end - start - translation, axis=1)
    static = np.flatnonzero(residual < 1.)
    motion = np.flatnonzero(residual >= 2.5)
    if len(static) < max(6, len(start) // 2):
        return 'translation_scope_unsupported', []
    findings = []
    for i in motion[np.argsort(-residual[motion])]:
        if any(np.linalg.norm(start[i] - np.asarray(row['before'][0])) < 12 for row in findings):
            continue
        now = np.linalg.norm(start[i] - start[static], axis=1)
        then = np.linalg.norm(end[i] - end[static], axis=1)
        difference = then-now
        local = np.flatnonzero((now >= 8) & (now <= 52) & (np.abs(difference) >= 2.5))
        if not len(local):
            continue
        j = local[np.argmin(now[local])]
        peer = static[j]
        findings.append({'before': [start[i].tolist(), start[peer].tolist()],
                         'after': [end[i].tolist(), end[peer].tolist()],
                         'before_distance_px': float(now[j]), 'after_distance_px': float(then[j]),
                         'distance_delta_px': float(difference[j]),
                         'change': 'separation' if difference[j] > 0 else 'approach',
                         'global_translation_xy': translation.tolist(),
                         'retained_matches': int(len(start)), 'translation_support': int(len(static)),
                         'physical_relation': None, 'domain': 'two tracked image points'})
        if len(findings) == 8:
            break
    return ('measured' if findings else 'no_scoped_distance_change'), findings


def predict(root, video, stream, clock, out, mode):
    began = perf_counter()
    history = root / 'history'
    sys.path[:0] = [str(history), str(history / 'benchmark')]
    from stage12 import SpatialStudy, paired_endpoints, quality
    from if16_research.common import frame_key

    out.mkdir()
    source = {'sha256': sha256(video.read_bytes()).hexdigest()}
    rasters = decode(video, stream, clock)
    # Per-window lag-1 and lag-2 calculations use the archived Stage 11/12 engine.
    # The experimental point query uses independent source-clock comparisons nearest 0.2 s.
    from collections import defaultdict
    from bisect import bisect_left
    windows = defaultdict(list)
    for r, pixels in zip(clock, rasters, strict=True):
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        base = r | {'source_frame': r['frame'], 't': r['seconds'], 'time_base': stream['time_base'],
                    'native_size': [stream['width'], stream['height']], 'rgb': pixels, 'gray': gray} | quality(gray)
        windows[int(r['seconds'] // 30)].append(base | {'frame_id': frame_key(source, base)})
    rows, trace, points = [], [], []
    cost = Counter()
    abstentions = Counter()
    for frames in windows.values():
        if mode == 'M':
            study = SpatialStudy(frames)
            _, status = paired_endpoints(frames, source, audit_regions=True, measure=study)
            rows.extend(study.arms['C'])
            trace.extend(status)
            cost.update(study.operations)
            cost['registration_attempts'] += len({tuple(r['pts']) for r in status if r['state'] != 'quality_abstention'})
            abstentions.update(study.unknown)
        elif mode == 'R':
            times = [r['t'] for r in frames]
            for j, end in enumerate(frames):
                if end['t'] - times[0] < .15:
                    continue
                target = end['t'] - .2
                k = bisect_left(times, target, 0, j)
                i = min({max(0, k-1), min(k, j-1)}, key=lambda k: abs(times[k] - target))
                start = frames[i]
                state, found = fit_point_support(start['gray'], end['gray'])
                cost['point_correspondence_pairs'] += 1
                abstentions[state] += 1
                refs = [start['frame_id'], end['frame_id']]
                support = [start['pts'], end['pts']]
                points.append({'pts': support, 'seconds': [start['t'], end['t']],
                               'time_base': stream['time_base'], 'state': state,
                               'comparison_frame_ids': refs, 'root': '|'.join(refs) + ':cr01_point_pair',
                               'scope': 'registered image-plane distance; no object identity', 'measurements': found})
    save(out / 'relations.json', {'version': RULE_VERSION, 'structured': rows, 'trace': trace, 'points': points})
    save(out / 'receipt.json', {'mode': mode, 'source_sha256': source['sha256'], 'time_base': stream['time_base'],
                               'source_frame_count': len(clock), 'raster_count': len(rasters), 'windows': len(windows),
                               'counts': cost, 'states': abstentions, 'seconds': perf_counter()-began})
