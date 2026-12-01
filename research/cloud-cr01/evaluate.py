"""Selection from video/receipts, then scoring from independent source witnesses."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys

import cv2
import numpy as np

from fixture import probe, save
from relation import decode

DIMS = tuple(f'D{i}' for i in range(1, 7))
BUDGETS = (4, 8, 12, 16, 24)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def catalog(root, case, mode):
    return read(root / 'predictions' / case / mode / 'catalog.json')['frames']


def select(root, case):
    history = root / 'history'
    sys.path[:0] = [str(history), str(history / 'benchmark')]
    from stage13 import uniform, basic_visual, multidim, HISTOGRAM, histogram
    from stage14_selection import bundles, complement

    case_root = root / 'predictions' / case
    a = read(case_root / 'A' / 'receipt.json')
    pool = [x | {'seconds': x['t']} for x in a['pool']]
    by_index = {r['source_frame']: r['pts'] for r in pool}
    video = root / 'media' / case / 'source.mp4'
    stream, pts = probe(video)
    rasters = decode(video, stream, pts)
    colors = [histogram(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), HISTOGRAM)
              for i, frame in enumerate(rasters) if i in by_index]
    distances = [0.] + [min(1., float(np.sqrt(max(0., 1 - np.sqrt(a * b).sum()))))
                        for a, b in zip(colors, colors[1:])]
    base = catalog(root, case, 'A')
    safe_pts = set(by_index.values())
    source_sha, time_base = a['source_sha256'], a['time_base']
    target_by_id = {f'{source_sha}:{r["source_frame"]}:{r["pts"]}:{time_base}': r for r in pool}
    enhanced = {r['pts']: {'pts': r['pts'], 'nominations': list(r['nominations'])} for r in base}
    if (case_root / 'M/done.json').exists():
        for reason in read(case_root / 'M/relations.json')['structured']:
            match = target_by_id.get(reason['frame_id'])
            if match:
                enhanced.setdefault(match['pts'], {'pts': match['pts'], 'nominations': []})['nominations'].append(reason)
    augmented = sorted(enhanced.values(), key=lambda r: r['pts'])
    opportunities = bundles(augmented)
    curves = {}
    point_edges = []
    if (case_root / 'R/done.json').exists():
        for edge in read(case_root / 'R/relations.json')['points']:
            if edge['measurements'] and set(edge['pts']) <= enhanced.keys():
                point_edges.append(edge['pts'])
    times = [r['t'] for r in pool]
    values = [r['pts'] for r in pool]
    for n in BUDGETS:
        if n > min(len(pool), len(base)):
            continue
        rows = {}
        rows['uniform'] = [values[i] for i in uniform(times, n)]
        rows['hsv'] = [values[i] for i in basic_visual(distances, n)]
        rows['historical'] = [values[i] for i in multidim(pool, base, n)[0]]
        _, allocation = multidim(pool, augmented, n)
        slots = {values[i]: v for i, v in allocation.items()}
        rows['measured'] = sorted(slots)
        rows['stage14_pair'], _ = complement(pool, augmented, n, slots, opportunities)
        anchors = [p for p, meta in slots.items() if meta['allocation'] == 'source range endpoint']
        picked = set(anchors[:n])
        feasible = [e for e in point_edges if 0 < len(set(e)-picked) <= n-len(picked)]
        if feasible:
            edge = max(feasible, key=lambda e: min(abs(p-a) for p in e if p not in picked for a in picked)
                       if picked else e[1]-e[0])
            picked.update(edge)
        for p in slots:
            if len(picked) == n:
                break
            picked.add(p)
        rows['point_pair'] = sorted(picked)
        for r in rows.values():
            if len(set(r)) != n or not set(r) <= safe_pts:
                raise ValueError(f'Unequal image budget {case}, {n}')
        curves[n] = rows
    return {'source_sha256': sha(video), 'eligible_pairs_stage14': len(opportunities[0]),
            'eligible_point_pairs': len(point_edges), 'curves': curves,
            'natural_base': [r['pts'] for r in base], 'natural_augmented': [r['pts'] for r in augmented]}


def assess(points, spec):
    hits = {role: sorted(set(pts) & points) for role, pts in spec['roles'].items()}
    groups = 0
    for ordered in spec['combinations']:
        previous = float('-inf')
        for role in ordered:
            previous = next((p for p in hits[role] if p > previous), float('inf'))
        groups += previous != float('inf')
    end_roles = ('before', 'after') if 'before' in hits else ('early', 'late')
    left, right = (hits.get(r, []) for r in end_roles)
    bracket = min(((b-a, a, b) for a in left for b in right if a < b), default=None)
    return {'roles': sum(bool(p) for p in hits.values()), 'role_total': len(hits),
            'ordered': groups, 'ordered_total': len(spec['combinations']), 'hits': hits,
            'bracket_pts': bracket,
            'bracket_seconds': float(bracket[0] * Fraction(spec['stream']['time_base'])) if bracket else None}


def upper(points, rubric, n):
    from stage14_selection import role_bound
    return role_bound({r: set(keys) & points for r, keys in rubric['roles'].items()}, n)


def expected_point(s, a, b):
    start, end = (s[p] for p in (a, b))
    actor1, actor2 = (r['actor_xywh_before_affine'] for r in (start, end))
    box1, box2 = (r['target_xywh_before_affine'] for r in (start, end))
    if actor1 is None or actor2 is None:
        return None
    dx = abs(box2[0] - actor2[0]) - abs(box1[0] - actor1[0])
    return 'separation' if dx >= 4 else 'approach' if dx <= -4 else 'stable'


def inside(point, box, pad=3):
    x, y, w, h = box
    return x-pad <= point[0] < x+w+pad and y-pad <= point[1] < y+h+pad


def matched_endpoints(measure, rows, endpoints):
    for prefix, pts in zip(('before', 'after'), endpoints, strict=True):
        frame = rows[pts]
        if frame['affine'] is not None or frame['visible_target_fraction'] < .6:
            return False
        actor, target = frame['actor_xywh_before_affine'], frame['target_xywh_before_affine']
        if not (inside(measure[prefix][0], actor) and inside(measure[prefix][1], target)):
            return False
    return True


def evaluate(root, case, selection):
    prediction = root / 'predictions' / case
    rubric = read(root / 'rubric' / f'{case}.json')
    expected_sha = rubric['sha256']
    if selection['source_sha256'] != expected_sha:
        raise ValueError(f'Rubric/prediction source drift for {case}')
    observed = {int(r['pts']): r for r in rubric['frames']}
    events = {p for name in rubric['event_roles'] for p in rubric['roles'][name]}
    spec = rubric['spec']
    scores = []
    for mode in ('A','B','C','T','D','M','R'):
        lock = prediction / mode / 'done.json'
        if not lock.exists():
            continue
        done = read(lock)
        if any(sha(lock.parent / f) != digest for f, digest in done['files'].items()):
            raise ValueError(f'Output drift in {lock.parent}')
        receipt = read(lock.parent / 'receipt.json')
        if receipt['source_sha256'] != expected_sha:
            raise ValueError('Receipt source identity mismatch')
        cost = {k: done[k] for k in ('wall_seconds', 'retained_bytes', 'peak_rss_bytes', 'peak_child_rss_bytes')}
        row = {'case': case, 'arm': mode, 'partition': spec['partition'], 'scene': spec['scene'],
               'variant': spec['variant'], 'source_sha256': expected_sha,
               'source_frames': receipt['source_frame_count'], 'analysis_rasters': receipt['raster_count'],
               'windows': receipt['windows'], 'nomination_calls': receipt['counts'].get('complete_nominator_calls', 0),
               'neighborhood_attempts': receipt['counts'].get('neighborhood_registration_attempts', 0),
               'adjacent_pairs': receipt['counts'].get('adjacent_registration_and_residual_pairs', 0),
               'cost': cost, 'span_seconds': receipt.get('span_seconds', {})}
        if 'pool' in receipt:
            pool = {r['pts'] for r in receipt['pool']}
            frames = catalog(root, case, mode)
            natural = {r['pts'] for r in frames}
            dims = {d: {r['pts'] for r in frames if d in r['image_dimensions']} for d in DIMS}
            measurements = [r for r in receipt['measurements'] if r['pts'] in events]
            row |= {'natural_count': len(natural), 'full_scan_rasters': len(observed) if mode == 'D' else 0,
                    'event_points': sorted(events), 'sampled_event_pts': sorted(events & pool),
                    'nominated_event_pts': sorted(events & natural),
                    'natural': assess(natural, rubric), 'sample': assess(pool, rubric),
                    'event_measurement_states': dict(Counter(m['neighborhood_state'] for m in measurements)),
                    'event_accepted_local_components': sum(r['neighborhood_components'] for r in measurements),
                    'event_valid_pair_targets': sum(bool(r['pair'] and r['pair']['registration_valid']) for r in measurements),
                    'event_roles_hit_by_dimension': {d: len(events & p) for d, p in dims.items()},
                    'roots_per_dim': {d: len({o for f in frames for r in f['nominations'] if r['dimension_id']==d
                                             for o in r['evidence_root_ids']}) for d in DIMS},
                    'root_overlap': {f'{a}:{b}': len({root for f in frames for r in f['nominations'] if r['dimension_id']==a
                                                       for root in r['evidence_root_ids']} &
                                                      {root for f in frames for r in f['nominations'] if r['dimension_id']==b
                                                       for root in r['evidence_root_ids']}) for a,b in combinations(DIMS,2)},
                    'dimension_catalog_frames': {d: len(p) for d, p in dims.items()},
                    'without_dimension': {d: assess(set().union(*(p for k,p in dims.items() if k != d)), rubric) for d in DIMS}}
            if events:
                row['first_failure'] = ('not_sampled' if not events & pool else
                                        'retained' if events & natural else
                                        'measured_component_without_nomination' if row['event_accepted_local_components'] else
                                        'no_accepted_neighborhood_component_or_qualified_nomination')
        else:
            rel = read(lock.parent / 'relations.json')
            shapes = Counter(r['measurement']['kind'] for r in rel['structured'])
            projected = {r['measurement']['target_pts'] for r in rel['structured'] if r['dimension_id'] == 'D3'}
            row |= {'structured': dict(shapes), 'projected': assess(projected, rubric),
                    'diagnostics': dict(Counter(r['state'] for r in rel['trace'])), 'operations': receipt['counts'],
                    'abstentions': receipt['states']}
            if mode == 'R':
                labels = Counter()
                for item in rel['points']:
                    expect = expected_point(observed, *item['pts'])
                    eligible = expect in ('approach', 'separation')
                    labels['expected_changed_pairs' if eligible else 'expected_stable_or_unlabelled_pairs'] += 1
                    if not item['measurements']:
                        continue
                    if not eligible:
                        labels['event_unrelated_pair_with_image_distance_change'] += 1
                    else:
                        labels['eligible_relation_pair_with_output'] += 1
                        if any(m['change'] == expect and matched_endpoints(m, observed, item['pts'])
                               for m in item['measurements']):
                            labels['geometrically_matched_correct_direction_pair'] += 1
                row.update(relations=dict(labels), comparison_edges=len(rel['points']))
        scores.append(row)

    curves = {n: {method: assess(set(p), rubric) for method, p in row.items()}
              for n, row in selection['curves'].items()}
    a_pool = {r['pts'] for r in read(prediction / 'A' / 'receipt.json')['pool']}
    natural = set(selection['natural_base'])
    augmented = set(selection['natural_augmented'])
    for n, row in curves.items():
        row['oracle_bound'] = {'coarse': upper(a_pool, rubric, int(n)),
                               'historical': upper(natural, rubric, int(n)),
                               'measured': upper(augmented, rubric, int(n))}
    return {'rows': scores, 'curves': curves, 'case': case, 'spec': spec,
            'eligible_pairs_stage14': selection['eligible_pairs_stage14'],
            'eligible_point_pairs': selection['eligible_point_pairs']}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('action', choices=['select', 'score'])
    cli.add_argument('root', type=Path)
    cli.add_argument('--suite', default='pilot')
    args = cli.parse_args()
    root = args.root.resolve()
    cv2.setNumThreads(1)
    history = root / 'history'
    sys.path[:0] = [str(history), str(history / 'benchmark')]
    names = read(root / f'{args.suite}.json')
    selected = root / 'selection'
    selected.mkdir(exist_ok=True)
    missing = []
    records = []
    for case in names:
        if not (root / 'predictions' / case / 'A/done.json').exists():
            missing.append(case)
            continue
        if args.action == 'select':
            save(selected / f'{case}.json', select(root, case))
        elif (selected / f'{case}.json').exists():
            records.append(evaluate(root, case, read(selected / f'{case}.json')))
        else:
            missing.append(case)
    if args.action == 'score':
        out = root / 'scores'
        out.mkdir(exist_ok=True)
        save(out / f'{args.suite}.json', {'cases': records, 'missing_A_or_selection': missing})
        columns = ['case', 'scene', 'partition', 'variant', 'arm', 'source_frames', 'analysis_rasters',
                   'full_scan_rasters', 'windows', 'nomination_calls', 'neighborhood_attempts', 'adjacent_pairs',
                   'natural_count', 'roles', 'role_total', 'ordered', 'ordered_total', 'first_failure',
                   'wall_seconds', 'retained_bytes', 'peak_rss_bytes', 'peak_child_rss_bytes']
        with (out / f'{args.suite}.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
            w.writeheader()
            for case in records:
                for row in case['rows']:
                    w.writerow(row | row.get('natural', {}) | row['cost'])
    print(args.action, args.suite, 'cases', len(names)-len(missing), 'missing', len(missing))


if __name__ == '__main__':
    main()
