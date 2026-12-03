"""Evaluate exact source addresses, nomination loci, and witnessed relations."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
from PIL import Image

from pipeline import digest, read, write

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / folder) for folder in ('cloud-cr03', 'cloud-cr02', 'cloud-cr01')]
from audit import grade, verify_chain
from evolution import item_observations
from fixtures import owner_masks
from review import NativeTruth

DIMS = tuple(f'D{i}' for i in range(1, 7))
ARMS = ('R0', 'R1', 'R3', 'R4')
SIZES = [(40, 36), (39, 37), (56, 39), (62, 66), (10, 9)]
CLOCK_COMBINATIONS = ('time', 'reasons', 'change', 'local', 'evolution')


class CompositeTruth(NativeTruth):
    def rgb(self, pts):
        return cv2.cvtColor(self.rasters[self.pts[pts]], cv2.COLOR_BGR2RGB)

    from functools import lru_cache

    @lru_cache(maxsize=96)
    def owners(self, pts):
        return owner_masks(self.frames[pts], SIZES, self.shape)


def compressed(path):
    with gzip.open(path, 'rt') as fh:
        return json.load(fh)


def pack(path, value):
    with gzip.GzipFile(filename=path, mode='wb', mtime=0) as fh:
        fh.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())


def hits(points, rubric):
    seen = sorted(set(points))
    role_points = {r: sorted(set(seen).intersection(values)) for r, values in rubric['roles'].items()}
    groups = []
    for group in rubric['combinations']:
        previous = -float('inf')
        for role in group:
            following = next((p for p in role_points[role] if p > previous), None)
            if following is None:
                break
            previous = following
        else:
            groups.append(group)
    relevant = set().union(*map(set, role_points.values()))
    spans = [p for p in seen if p not in relevant]
    return {'addresses': len(seen), 'role_hits': [k for k, v in role_points.items() if v],
            'role_pts': role_points, 'ordered_groups': groups, 'outside_slots': len(spans),
            'repeated_slot_addresses': len(relevant) - sum(bool(v) for v in role_points.values())}


def loci(row):
    # Raw proposal geometry can be stored outside the generic measurement field.
    fields = ('applicable_region', 'comparison_frame_ids', 'measurement', 'component',
              'context_edge_xy', 'distance_px', 'image_shift_xy', 'bbox_side',
              'gap_source_frame_ids', 'alternative_explanations')
    return {key: row[key] for key in fields if key in row}


def identity(row):
    return tuple(sorted(row['evidence_root_ids'])), json.dumps(loci(row), sort_keys=True)


def audit_nomination(target, path, raw, truth, rubric):
    dims = defaultdict(set)
    measures = defaultdict(set)
    counts = Counter()
    rows = []
    by_root = defaultdict(list)
    by_pixel = defaultdict(list)
    support = []
    for frame in raw['frames']:
        pts = frame['pts']
        pixel = sha256(truth.rgb(pts).tobytes()).hexdigest()
        by_pixel[pixel].append(pts)
        frame_rows = []
        for nomination in frame['nominations']:
            dimension = nomination['dimension_id']
            counts[dimension] += 1
            dims[dimension].add(pts)
            key = identity(nomination)
            measures[dimension].add(key)
            roots, _ = key
            row = {'dimension': dimension, 'reason': nomination['role'], 'roots': roots,
                   'family': nomination['evidence_family'], 'locus': loci(nomination)}
            frame_rows.append(row)
            for root in roots:
                by_root[root].append({'pts': pts, **row})
        roles = [role for role, times in rubric['roles'].items() if pts in times]
        support.append({'pts': pts, 'frame_id': frame['frame_id'], 'rgb_sha256': pixel, 'roles': roles, 'rows': frame_rows})
        for a, b in combinations(frame_rows, 2):
            if a['dimension'] != b['dimension'] and set(a['roots']).isdisjoint(b['roots']):
                rows.append({'pts': pts, 'dimensions': sorted((a['dimension'], b['dimension']))})
    pack(path / (target + '-support.json.gz'), support)
    full = set().union(*dims.values())
    combo_rows = {}
    for n in (1, 2, 3, 5, 6):
        for combo in combinations(DIMS, n):
            pts = set().union(*(dims[d] for d in combo))
            matrix = hits(pts, rubric)
            matrix['pixel_count'] = sum(bool(pts.intersection(addresses)) for addresses in by_pixel.values())
            matrix['distinct_measurement_loci'] = len(set().union(*(measures[d] for d in combo)))
            combo_rows['+'.join(combo)] = matrix
    full_hits = hits(full, rubric)
    unique = {}
    for d in DIMS:
        without = [other for other in DIMS if other != d]
        parallel = set().union(*(dims[other] for other in without))
        supporters = hits(parallel, rubric)
        unique[d] = {'addresses': sorted(dims[d] - parallel), 'reason_count': counts[d],
                     'role_loss': sorted(set(full_hits['role_hits']) - set(supporters['role_hits'])),
                     'ordered_loss': [r for r in full_hits['ordered_groups'] if r not in supporters['ordered_groups']],
                     'exclusive_measurement_loci': len(measures[d] - set().union(*(measures[other] for other in without)))}
    shared = []
    for root, entries in by_root.items():
        dimensions = set(e['dimension'] for e in entries)
        variants = {json.dumps(e['locus'], sort_keys=True) for e in entries}
        if len(dimensions) > 1:
            shared.append({'root': root, 'dimensions': sorted(dimensions), 'distinct_loci': len(variants),
                           'pts': sorted(set(e['pts'] for e in entries))})
    return {'sets': dims, 'unique': unique, 'combos': combo_rows,
            'same_image_disjoint_roots': len({r['pts'] for r in rows}),
            'shared_cross_dimension_roots': len(shared),
            'shared_roots_distinct_loci': sum(r['distinct_loci'] > 1 for r in shared),
            'shared_root_sample': shared[:6], 'equal_pixel_multiple_addresses': sum(len(v) - 1 for v in by_pixel.values())}


def sample(rows, cap=24):
    return rows if len(rows) <= cap else [rows[round(i * (len(rows) - 1) / (cap - 1))] for i in range(cap)]


def inspect_relations(bundle, truth, rubric):
    route = read(bundle / 'routes.json')
    raw = compressed(bundle / 'measurements.json.gz')
    observable = {p for values in rubric['roles'].values() for p in values}
    target_owners = {'micro': {5}, 'flash': {5}, 'parallax': {1},
                     'relay': {1, 2, 3}, 'independent': {1, 2, 3}, 'screen': {1},
                     'absorbed': {1}}.get(rubric['spec']['scene'], {1, 2})
    chain_keys = set()
    for channel, results in raw['evolution'].items():
        for chain in results['chains'] + results['extended']:
            chain_keys.update(((a,b), channel, k) for a,b,k in zip(chain['pts'], chain['pts'][1:], chain['keys']))
    samples = defaultdict(list)
    evaluated = {}
    cache = {}
    for item in raw['comparisons']:
        for channel in ('R1', 'R3', 'R4'):
            if channel not in item['arms']:
                continue
            for row in item_observations(item, channel):
                key = tuple(item['pts']), channel, row['key']
                if key in chain_keys:
                    evaluated[key] = grade(row, truth, cache)
                samples[channel].append((key, row))
        for i, row in enumerate(item.get('R0', {}).get('measurements', [])):
            samples['R0'].append((item['pts'], i, row))
    audits = {}
    for channel in ARMS:
        rows = []
        if channel == 'R0':
            for (p, q), i, row in sample(samples[channel]):
                checks = [truth.verify_point(p, q, a, b) for a, b in zip(row['before'], row['after'], strict=True)]
                rows.append({'pts': [p, q], 'ordinal': i, 'verdict': 'supported_point_pair'
                             if all(c[0] == 'supported' for c in checks) else 'unverified_point_pair',
                             'layers': [c[1] for c in checks], 'point_checks': [c[0] for c in checks]})
        else:
            for key, row in sample(samples[channel]):
                rows.append(evaluated[key] if key in evaluated else grade(row, truth, cache))
        audits[channel] = {'count': len(samples[channel]), 'graded': dict(Counter(r['verdict'] for r in rows)),
                           'graded_rows': rows}
    rank = {p: i for i, p in enumerate(truth.pts)}
    chain_cache = {}
    by_id = {}
    for channel, results in raw['evolution'].items():
        for chain in results['chains'] + results['extended']:
            data = (channel, tuple(chain['pts']), tuple(chain['roots']), tuple(chain['keys']))
            key = sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()
            state, owners = verify_chain(chain, channel, evaluated, truth, list(rank), rank, chain_cache)
            by_id[key] = {'verification': state, 'owners': owners, 'stride_count': len(chain['roots']),
                          'pts': chain['pts'], 'states': chain['states'], 'roots': chain['roots'], 'channel': channel,
                          'slot_pts': [p for p in chain['pts'] if p in observable],
                          'target_anchor': bool(owners and target_owners.intersection(owners)),
                          'target_pair': bool(owners and set(owners) == {1, 2})}
    for record in route['evolution']:
        assert record['id'] in by_id
        assert record['pts'] == by_id[record['id']]['pts']
    return audits, by_id, {arm: {p for pair in samples[arm] for p in pair[0][0] if arm != 'R0'}
                          if arm != 'R0' else {p for row in samples[arm] for p in row[0]} for arm in ARMS}


def combinations_audit(routes, rubric):
    by_route = {k: set(hits(v, rubric)['role_hits']) for k, v in routes.items()}
    choices = [k for k in CLOCK_COMBINATIONS if k in by_route]
    coverage = lambda names: sorted(set().union(*(by_route[k] for k in names)))
    output = {}
    for n in (1, 2, 3):
        greedy = []
        for _ in range(min(n, len(choices))):
            greedy.append(max((k for k in choices if k not in greedy), key=lambda k: len(coverage([*greedy, k]))))
        joint = max(combinations(choices, min(n, len(choices))), key=lambda ks: len(coverage(ks)))
        fixed = choices[:n]
        output[str(n)] = {name: {'routes': list(ks), 'roles': coverage(ks),
                                  'distinct_addresses': len({p for k in ks for p in routes[k]})}
                          for name, ks in [('fixed', fixed), ('greedy', greedy), ('joint', joint)]}
    return output


def gap_result(path, rubric):
    if not path.is_file():
        return None
    data = compressed(path)
    dacf = read(path.with_name('dacf.json'))
    direct = list(map(int, data['direct']))
    arms = {'direct': direct, 'dense': data['densePts'], 'fixed': data['fixedPts'],
            'DACF': data['dacfPts'], 'AMR_time': data['time']['pts'], 'AMR_space': data['space']['pts']}
    compact = {key: hits(pts, rubric) for key, pts in arms.items()}
    geometry = data['space'].get('geometry', {})
    time = data['time']
    edge = [m.get('edge') for m in time.get('temporal', {}).get('measurements', [])]
    def stats(trial):
        return {key: trial[key] for key in ('scoped_calculations', 'children', 'faults', 'host_status', 'cache_hit')}
    return {'scope': data['scope'], 'duration': data['range_seconds'][1] - data['range_seconds'][0],
            'native_roi': data['roi'], 'arms': compact, 'time': stats(time),
            'space': stats(data['space']), 'repeat_time': stats(data['repeatTime']),
            'repeat_space': stats(data['repeatSpace']), 'time_edges': edge, 'geometry': geometry,
            'dacf_selected': dacf['selected'], 'dacf_path_total': dacf['total_cumulative_raw_mad'],
            'actual_scan_trigger_brackets': len(dacf['scan_trigger_ranges']),
            'attachments': data['metadata_attachments'], 'trigger_tool': data['triggers'],
            'fixed_status': data['fixed'].get('status')}


def one(root, case, output):
    rubric = read(root / 'rubric' / (case + '.json'))
    bundle = root / 'bundle' / case
    source = root / 'media' / case / 'source.mp4'
    truth = CompositeTruth(source, rubric)
    manifest = read(bundle / 'manifest.json')
    assert list(truth.pts) == [row['pts'] for row in manifest['pool']]
    assert all(sha256(truth.rgb(int(p)).tobytes()).hexdigest() == sha
               for p, sha in rubric['review_rgb_sha256'].items())
    nom = audit_nomination(case, output, read(bundle / 'catalog.json'), truth, rubric)
    full = set().union(*nom.pop('sets').values())
    relation, chains, relation_pts = inspect_relations(bundle, truth, rubric)
    for channel, pts in relation_pts.items():
        relation[channel]['addresses'] = hits(pts, rubric)
        relation[channel]['new_catalogue_addresses'] = sorted(pts - full)
        nom['combos']['full+' + channel] = hits(full | pts, rubric)
    e_points = {p for row in chains.values() for p in row['pts']}
    nom['combos']['full+E'] = hits(full | e_points, rubric)
    nom['combos']['full+relations'] = hits(full.union(e_points, *relation_pts.values()), rubric)
    query = compressed(root / 'query' / case / 'result.json.gz')
    assert query['source_sha256'] == rubric['sha256']
    modes = {}
    for mode, result in query['modes'].items():
        view = {k: hits(v, rubric) for k, v in result['routes'].items()}
        combined = set().union(*map(set, result['routes'].values()))
        assert combined <= set(map(int, result['receipts']))
        view['union'] = hits(combined, rubric)
        view['direct_endpoints'] = hits([min(truth.pts), max(truth.pts)], rubric)
        modes[mode] = view | {'metadata_calls': sum(call['attachments'] == 0 for call in result['calls']),
                              'originals': len(result['receipts']),
                              'rendered_metadata_bytes': sum(c.get('rendered_bytes', 0) for c in result['calls']
                                                             if not c['attachments'])}
    e_results = next(call['value'] for call in query['modes']['D']['calls']
                     if call['tool'] == 'evidence_routes' and call['args']['channel'] == 'relation_evolution')
    offered = [{**chains[row['sequence_id']], 'sequence_id': row['sequence_id'],
                'catalogue_addresses': row['catalogue_addresses']} for row in e_results['items']]
    requested = set(query['modes']['D']['routes']['evolution'])
    without = set().union(*(set(p) for k,p in query['modes']['D']['routes'].items() if k != 'evolution'))
    pack(output / (case + '-chain-review.json.gz'), chains)
    density = {}
    for arm in ('A', 'B', 'C', 'D'):
        file = root / 'predictions' / case / arm / 'receipt.json'
        if file.exists():
            rec = read(file)
            density[arm] = {'analysed': rec['raster_count'], 'window_count': rec['windows'],
                            'sample_pool': hits([p['pts'] for p in rec['pool']], rubric),
                            'nominations': hits(rec['catalogue_pts'], rubric)}
    witness_dir = output / 'witnesses' / case
    witness_dir.mkdir(parents=True, exist_ok=True)
    source_points = list(truth.pts)
    witness = {values[len(values) // 2] for values in rubric['roles'].values()}
    if rubric['spec']['scene'] in ('matched-joint', 'matched-split'):
        witness.update([source_points[0], source_points[len(source_points) // 2], source_points[-1]])
    for p in sorted(witness):
        Image.fromarray(truth.rgb(p)).save(witness_dir / f'{p}.png', optimize=True)
    compact = {'case': case, 'sha256': rubric['sha256'], 'rubric_digest': digest(root / 'rubric' / (case + '.json')),
               'family': rubric['spec']['scene'], 'split': rubric['spec']['partition'],
               'native_clock': [f['pts'] for f in rubric['frames']], 'stream': rubric['stream'],
               'role_windows': rubric['roles'], 'eligible_groups': rubric['combinations'],
               'witnesses': {p: sha256(truth.rgb(p).tobytes()).hexdigest() for p in sorted(witness)},
               'nomination': nom, 'relations': relation,
               'evolution': {'rows': len(chains), 'by_verification': dict(Counter(r['verification'] for r in chains.values())),
                             'verified_target_pair': sum(r['verification'] == 'verified_transition' and r['target_pair']
                                                         for r in chains.values()),
                             'rows_returned': len(offered), 'offered': offered,
                             'all_address_coverage': hits(e_points, rubric), 'new_addresses': sorted(e_points - full),
                             'requested_new_to_catalogue': sorted(requested - full),
                             'new_roles_in_queries': sorted(set(hits(requested | without, rubric)['role_hits']) -
                                                            set(hits(without, rubric)['role_hits'])),
                             'nonlocal_context_role_pts': sorted({p for r in offered if not r['target_anchor']
                                                                  for p in r['slot_pts'] if p in requested})},
               'navigation': modes, 'discovery': {d: {k: v for k,v in row.items() if k != 'calls' and k != 'routeRoots'}
                                                    for d,row in query['discovery'].items()},
               'density': density, 'query_combination': combinations_audit(query['modes']['D']['routes'], rubric),
               'gap': gap_result(root / 'gap' / case / 'result.json.gz', rubric)}
    return compact


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('split', choices=('development', 'holdout'))
    cli.add_argument('output', type=Path)
    cli.add_argument('--select', nargs='+')
    args = cli.parse_args()
    cv2.setNumThreads(1)
    root = args.root.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    result = []
    for name in read(root / f'{args.split}.json'):
        if args.select and name not in args.select:
            continue
        result.append(one(root, name, args.output))
        print(name, 'scored', flush=True)
    pack(args.output / (args.split + '-scored.json.gz'), result)
