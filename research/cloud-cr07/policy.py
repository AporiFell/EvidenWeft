"""Observation selection on clocks, measurements and capabilities. No rubric input."""
from collections import defaultdict
from statistics import mean

from common import CR06, STUDY, read
from analysis import count, point_cases, rotate, spread
from reference import CARRIERS, DIMS, intersection, pt, unique

ARMS = ('time', 'multi', 'direct', 'fixed_cross', 'historical', 'video_weight', 'local_weight',
        'cr05_time', 'cr05_root', 'same_frame', 'reference_mix', 'native_endpoints',
        'host_links', 'native_range', 'host_amr')
WEIGHT_ARMS = ('historical', 'video_weight', 'local_weight')


def facts(native, p, d='D2'):
    return native[p]['properties'][d]


def time(native, p):
    return native[p]['clock'][1]


def anchor_pts(native):
    clock = sorted(native)
    start, end = (time(native, p) for p in (clock[0], clock[-1]))
    target = start + STUDY['known_address_fraction'] * (end - start)
    return min(clock, key=lambda p: (abs(time(native, p) - target), p))


def rooted_pairs(doc):
    ordered = defaultdict(set)
    evidence = defaultdict(list)
    for row in doc['nominations']['D2']:
        endpoints = sorted({pt(f) for f in row['comparison_frame_ids']})
        if len(endpoints) == 2:
            for root in row['evidence_root_ids']:
                ordered[root].add(tuple(endpoints))
                evidence[root].append({'pts': pt(row['frame_id']), 'roi': row['applicable_region'],
                                       'analysis_window': row['analysis_window'],
                                       'bbox_side': row['bbox_side']})
    assert all(len(v) == 1 for v in ordered.values())
    return {root: {'pts': list(next(iter(v))), 'regions': evidence[root]} for root, v in ordered.items()}


def calibration_support(native, candidates):
    roots = {r for p in candidates for r in facts(native, p)['roots']}
    addresses = set(candidates) | {q for p in candidates for q in facts(native, p)['compare_pts']}
    return addresses, roots


def cell(pts, truth):
    row = count(pts, truth)
    return {k: row[k] for k in ('n', 'pass', 'fail', 'unknown', 'weight', 'interval')}


def history_baseline():
    sources = read(CR06 / 'results/sources.json')
    return {name: {d: item['D2']['weight'] for d, item in
                   read(CR06 / 'results' / row['matrix'])['B_native'].items() if d in CARRIERS}
            for name, row in sources.items()}


def carrier_study(native, truth, pools, case, history):
    clock = sorted(native)
    start, end = time(native, clock[0]), time(native, clock[-1])
    block = {p: min(3, int((time(native, p) - start) * 4 / (end - start))) for p in clock}
    partitions = {q: [p for p in clock if block[p] == q] for q in range(4)}
    by_method = {arm: [] for arm in WEIGHT_ARMS}
    logs = {}
    for q, test in partitions.items():
        test_address, test_roots = calibration_support(native, test)
        safe = []
        for p in clock:
            if block[p] % 2 == q % 2 or p in test_address:
                continue
            prop = facts(native, p)
            if not (test_roots.intersection(prop['roots']) or test_address.intersection(prop['compare_pts'])):
                safe.append(p)
        safe_addresses, safe_roots = calibration_support(native, safe)
        assert not (safe_addresses & test_address or safe_roots & test_roots)
        entries = {}
        for d in CARRIERS:
            carrier = set(pools[d])
            distant = [p for p in safe if p in carrier]
            near = [p for p in distant if block[p] == q ^ 1]
            observed = [p for p in test if p in carrier]
            historical = [weights[d] for name, weights in history.items()
                          if name != case and weights[d] is not None]
            entries[d] = {'observed': cell(observed, truth), 'test_pts': observed,
                          'video': cell(distant, truth), 'video_pts': distant,
                          'local': cell(near, truth), 'local_pts': near,
                          'historical': mean(historical) if historical else None, 'history_size': len(historical)}
        selected_carriers = {}
        for method in WEIGHT_ARMS:
            def ranking(dim):
                value = entries[dim]['historical'] if method == 'historical' else entries[dim][
                    'video' if method == 'video_weight' else 'local']['weight']
                return value is None, -(value or 0), dim

            ranked = sorted(CARRIERS, key=ranking)[:2]
            selected_carriers[method] = ranked
            by_method[method].append(rotate([spread([p for p in entries[d]['test_pts'] if truth[p] is True])
                                            for d in ranked]))
        logs[q] = {'test_clock_pts': test, 'eligible_calibration_pts': safe, 'disjoint_source_support': True,
                   'disjoint_roots': True, 'carrier_cells': entries, 'selection': selected_carriers}
    return {key: rotate(rows) for key, rows in by_method.items()}, logs


def change_centers(native, known, positive):
    span = time(native, max(native)) - time(native, min(native))
    ranked = sorted(positive, key=lambda p: (-(facts(native, p)['strength'] or 0), p))
    centers = []
    for p in ranked:
        if p not in known and all(abs(time(native, p) - time(native, q)) >= span / 8 for q in centers):
            centers.append(p)
        if len(centers) == 2:
            break
    return centers


def cross_time_references(native, values, pools, centers):
    clock = sorted(native)
    span = time(native, clock[-1]) - time(native, clock[0])
    reference_inventory = [set(pools[k]) for k in ('D6', 'T')] + [set(clock)]
    scores = {}
    for p in centers:
        enough_after = min(time(native, clock[-1]), time(native, p) + span / 4)
        enough_before = max(time(native, clock[0]), time(native, p) - span / 4)
        for side, lo, hi in (('before', enough_before, time(native, p) - span / 16),
                             ('after', time(native, p) + span / 16, enough_after)):
            candidates = {q for q in clock if lo <= time(native, q) <= hi and values[q] is False}
            inventory = next((candidate for group in reference_inventory if (candidate := group & candidates)), set())
            if inventory:
                scores[p, side] = min(inventory, key=lambda q: (abs(time(native, q) - (lo + hi) / 2), q))
    return scores


def range_candidates(native, seed):
    if seed is None:
        return None
    ref = facts(native, seed)
    roi = ref['boxes'][0] if ref['boxes'] else None
    if not roi:
        return None
    basis = [time(native, p) for p in [seed, *ref['compare_pts']]]
    lo, hi = min(basis) - .35, max(basis) + .35
    inspected = sorted(p for p in native if lo <= time(native, p) <= hi)
    positives = [p for p in inspected if any(intersection(roi, box) for box in facts(native, p)['boxes'])]
    return {'seed': seed, 'seed_roots': ref['roots'], 'roi': roi, 'context_range_seconds': [
            max(lo, time(native, min(native))), min(hi, time(native, max(native)))],
            'inspected': inspected, 'passed': positives,
            'unknown': [p for p in inspected if facts(native, p)['value'] is None],
            'scoped_root_count': len({(native[p]['scope'], r) for p in inspected for r in facts(native, p)['roots']}),
            'new_kernel_calls': 0}


def build_plan(doc, navigation, history):
    native = {int(p): row for p, row in doc['native'].items()}
    pools = doc['pools']
    clock = doc['clock']
    known = [anchor_pts(native)]
    base = point_cases(doc['native'])
    d2 = base['D2']
    positive = [p for p in clock if d2[p] is True]
    weighted, calibration = carrier_study(native, d2, pools, doc['case'], history)
    centers = change_centers(native, known, positive)
    refs = cross_time_references(native, d2, pools, centers)
    mix = []
    for i, p in enumerate(centers):
        mix.extend([p])
        mix.extend(refs[p, side] for side in (('before', 'after') if i == 0 else ('after',)) if (p, side) in refs)
    exact = rooted_pairs(doc)
    edge_root_ids = []
    endpoint_order = []
    for seed in [*known, *centers]:
        matching = [(root, val) for root, val in exact.items() if seed in val['pts']]
        if matching:
            root, pair = min(matching, key=lambda x: (x[1]['pts'][-1] - x[1]['pts'][0], x[0]))
            endpoint_order.extend(pair['pts'])
            edge_root_ids.append(root)
    range_seed = next((p for p in [*known, *centers] if facts(native, p)['boxes']), None)
    scoped = range_candidates(native, range_seed)
    host_amr = navigation.get('amr')
    primary = {'time': spread(clock), 'multi': rotate([spread(pools[d]) for d in DIMS]),
               'direct': spread(positive), 'fixed_cross': spread([p for p in pools['D1'] if d2[p] is True]),
               **weighted, 'cr05_time': navigation['views']['time'], 'cr05_root': navigation['views']['common_root'],
               'same_frame': spread([p for p in clock if base['D1_AND_D2'][p] is True]),
               'reference_mix': mix, 'native_endpoints': endpoint_order,
               'host_links': navigation.get('linked_pts', []),
               'native_range': [] if not scoped else unique([scoped['seed'], *spread(scoped['passed'])]),
               'host_amr': [] if not host_amr else host_amr['candidate_pts']}
    result = {}
    fallback = spread(clock)
    for mode, ordered in primary.items():
        pure = unique([p for p in ordered if p in native and p not in known])
        actual = unique([*known, *pure, *fallback])[:STUDY['images_per_arm']]
        result[mode] = {'pure': pure, 'requested': actual,
                        'common_time_fill': [p for p in actual if p not in pure and p not in known]}
    return {'known': known, 'arms': result, 'calibration': calibration, 'change_centers': centers,
            'reference_choices': [{'seed': p, 'direction': side, 'pts': value}
                                  for (p, side), value in refs.items()],
            'chosen_native_roots': edge_root_ids, 'native_roots': exact, 'native_range': scoped}
