"""Replay CR-06 filtering and real sparse recomputation in both orders."""
from common import STUDY
from analysis import point_cases
from reference import by_window, intersection, perform, source_frames
from replay import score


def scoped(native, retained, first, second):
    seed = next((p for p in retained if native[str(p)]['properties'][first]['boxes']), None)
    if seed is None:
        return None
    source = native[str(seed)]
    prop = source['properties'][first]
    box = prop['boxes'][0]
    times = [native[str(p)]['clock'][1] for p in [seed, *prop['compare_pts']]]
    lo, hi = min(times) - .35, max(times) + .35
    tested = {int(p): row['properties'][second] for p, row in native.items() if lo <= row['clock'][1] <= hi}
    pass_pts = [p for p, q in tested.items() if any(intersection(box, candidate) for candidate in q['boxes'])]
    return {'seed': seed, 'roi': box, 'seed_roots': prop['roots'], 'range_seconds': [lo, hi],
            'tested': list(tested), 'passed': pass_pts, 'new_to_first_pass': sorted(set(pass_pts) - set(retained)),
            'unknown': [p for p, q in tested.items() if q['value'] is None],
            'measurement_roots': {p: tested[p]['roots'] for p in pass_pts}, 'new_kernels': 0}


def run(runtime, doc, video, rubric):
    if doc['case'] not in STUDY['order']:
        return None
    engine, _, _, params, quality = runtime
    frames, stream = source_frames(video, quality)
    origin = {'sha256': doc['sha256'], 'time_base': stream['time_base']}
    initial = doc['pools']['T']
    native = doc['native']
    base = point_cases(native)
    result = {}
    for first, second in (('D2', 'D3'), ('D3', 'D2')):
        existing = [p for p in initial if p in doc['pools'][first]]
        pass_first = [p for p in initial if base[first][p] is True]
        native_second = [p for p in pass_first if base[second][p] is True]
        sparse, windows = {}, []
        for group in by_window([f for f in frames if f['pts'] in pass_first]).values():
            snapshot, _, scope = perform(engine, origin, group, params.max_gap_s)
            sparse.update(snapshot)
            windows.append(scope)
        recomputed = [p for p in pass_first if sparse[p]['properties'][second]['value'] is True]
        range_result = scoped(native, pass_first, first, second)
        outputs = {'A_overlap': [p for p in existing if p in doc['pools'][second]], 'B_native': native_second,
                   'C_sparse': recomputed, 'D_native_range': range_result['passed'] if range_result else []}
        result[f'{first}_then_{second}'] = {
            'initial': initial, 'first_nominations': existing, 'first_pass': pass_first, 'output': outputs,
            'first_score': score(pass_first, rubric),
            'native_unknown_first': [p for p in initial if base[first][p] is None],
            'native_unknown_second': [p for p in pass_first if base[second][p] is None],
            'sparse_unknown_second': [p for p in pass_first if sparse[p]['properties'][second]['value'] is None],
            'new_sparse_measurement': sorted(set(recomputed) - set(native_second)),
            'lost_native_measurement': sorted(set(native_second) - set(recomputed)),
            'native_lineage': {p: native[str(p)]['properties'][second] for p in pass_first},
            'sparse_metrics': {p: {'incoming_gap_seconds': row['incoming_gap_seconds'], 'context': row['scope'],
                                    **row['properties'][second]} for p, row in sparse.items()},
            'sparse_windows': windows, 'range': range_result,
            'scored': {name: score(pts, rubric) for name, pts in outputs.items()},
            'attributes_via_native_reference': {name: {
                a: sum(base[a][p] is True for p in pts) for a in ('D2', 'D3', 'D1_AND_D2')
            } for name, pts in outputs.items()}
        }
    a, b = result.values()
    assert a['output']['A_overlap'] == b['output']['A_overlap']
    assert a['output']['B_native'] == b['output']['B_native']
    return result
