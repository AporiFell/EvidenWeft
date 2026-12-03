"""Export bounded public receipts, measured coverage and native source witnesses."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
from shutil import copyfile
from statistics import median

from PIL import Image

DIMS = tuple(f'D{i}' for i in range(1, 7))
MODES = ('A', 'B', 'C', 'D')
FULL = '+'.join(DIMS)
ROUTES = ('time', 'reasons', 'change', 'local', 'evolution')


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as fh:
        return json.load(fh)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.gz':
        with gzip.GzipFile(filename=path, mode='wb', mtime=0) as f:
            f.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode())
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def sanitize(value, scratch):
    if isinstance(value, str):
        return value.replace(str(scratch), '<scratch>')
    if isinstance(value, list):
        return [sanitize(v, scratch) for v in value]
    if isinstance(value, dict):
        return {k: sanitize(v, scratch) for k,v in value.items()}
    return value


def merge(rows):
    return {'roles': sum(len(x['role_hits']) for x in rows),
            'ordered': sum(len(x['ordered_groups']) for x in rows),
            'addresses': sum(x['addresses'] for x in rows),
            'outside': sum(x['outside_slots'] for x in rows),
            'repeated_slot_addresses': sum(x['repeated_slot_addresses'] for x in rows)}


def summarize(rows):
    nom = {}
    for combo in rows[0]['nomination']['combos']:
        cells = [r['nomination']['combos'][combo] for r in rows]
        nom[combo] = merge(cells)
        if 'pixel_count' in cells[0]:
            nom[combo]['pixel_count'] = sum(c['pixel_count'] for c in cells)
            nom[combo]['distinct_measurement_loci'] = sum(c['distinct_measurement_loci'] for c in cells)
    nav = {}
    for mode in MODES:
        items = [r['navigation'][mode] for r in rows]
        nav[mode] = merge([x['union'] for x in items]) | {
            'metadata_calls': sum(x['metadata_calls'] for x in items),
            'rendered_metadata_bytes': sum(x['rendered_metadata_bytes'] for x in items),
            'direct_endpoints': merge([x['direct_endpoints'] for x in items]),
            'routes': {k: merge([x[k] for x in items if k in x]) for k in ROUTES if k in items[0]}}
    relation = {}
    for arm in ('R0','R1','R3','R4'):
        items = [r['relations'][arm] for r in rows]
        grades = Counter()
        for row in items:
            grades.update(row['graded'])
        relation[arm] = {'rows': sum(x['count'] for x in items), 'graded': dict(grades),
                         'new_addresses': sum(len(x['new_catalogue_addresses']) for x in items)}
    e = [r['evolution'] for r in rows]
    e_states = Counter()
    for r in e:
        e_states.update(r['by_verification'])
    gaps = [r['gap'] for r in rows if r['gap']]
    gap = {}
    if gaps:
        gap = {name: merge([r['arms'][name] for r in gaps]) for name in gaps[0]['arms']}
        gap.update({'cases': len(gaps), 'median_scope_seconds': median(r['duration'] for r in gaps),
                    'time_calculations': sum(len(r['time']['scoped_calculations']) for r in gaps),
                    'space_calculations': sum(len(r['space']['scoped_calculations']) for r in gaps),
                    'time_cache_hits': sum(r['repeat_time']['cache_hit'] for r in gaps),
                    'space_cache_hits': sum(r['repeat_space']['cache_hit'] for r in gaps),
                    'metadata_attachments': sum(r['attachments'] for r in gaps)})
    return {'cases': len(rows), 'native_addresses': sum(len(r['native_clock']) for r in rows),
            'registered_roles': sum(len(r['role_windows']) for r in rows),
            'registered_ordered': sum(len(r['eligible_groups']) for r in rows),
            'navigation': nav, 'subsets': nom, 'dimensions': {
                d: {key: sum(len(x) if isinstance(x, list) else x for x in
                             (r['nomination']['unique'][d][key] for r in rows)) for key in
                    ('addresses', 'role_loss', 'ordered_loss', 'exclusive_measurement_loci', 'reason_count')}
                for d in DIMS},
            **{key: sum(r['nomination'][key] for r in rows) for key in
               ('same_image_disjoint_roots', 'shared_cross_dimension_roots', 'shared_roots_distinct_loci',
                'equal_pixel_multiple_addresses')},
            'relation': relation, 'evolution': {
                'rows': sum(x['rows'] for x in e), 'verification': dict(e_states),
                'verified_target_pair': sum(x['verified_target_pair'] for x in e),
                'rows_returned': sum(x['rows_returned'] for x in e),
                'new_full_catalogue_addresses': sum(len(x['new_addresses']) for x in e),
                'selected_new_catalogue_addresses': sum(len(x['requested_new_to_catalogue']) for x in e),
                'new_roles_in_queries': sum(len(x['new_roles_in_queries']) for x in e),
                'potential_nonlocal_role_addresses': sum(len(x['nonlocal_context_role_pts']) for x in e)},
            'gap': gap, 'query_combination': {
                str(n): {name: sum(len(r['query_combination'][str(n)][name]['roles']) for r in rows)
                         for name in ('fixed', 'greedy', 'joint')} for n in (1, 2, 3)}}


FACTS = {
    'simple-static': ('基础足够', '纹理布局保持；用分隔开的原图检查。', '可见位置相近不意味着视频在任意时刻都不变。'),
    'micro': ('局部缺口', '小黄色纹理短时平移后恢复。全局显著变化来自大绿纹理。', '只看强差异区域可能将两次不同变化混为一次。'),
    'screen': ('不可观测', '橙色纹理一度完全不可见，遮挡前后有可核对画面。', '完全遮挡期间的轨迹与跨遮挡身份无法由可见像素唯一确定。'),
    'negative': ('高级负担', '两块指定纹理各自在不同时间移动。', '环境关系或同一纹理内部的共同位移不能证明指定两块共同位移。'),
    'matched-joint': ('首尾同像', '指定两块纹理中段有等向等量的投影位移，终态恢复。', '仅凭首尾两帧无法区分中段独立变化。'),
    'matched-split': ('首尾同像反例', '两块纹理在中段产生不同投影位移，终态恢复。', '直接从首尾或任意局部共移推断指定两块是有误的。'),
    'relay': ('后续关系', '一块先接近，之后两块同移，最后分离；第三块关系也变化。', '可证实的是有时序的可见投影关系。'),
    'flash': ('瞬态', '缓动和明显的局部事件之间出现短时黄色格片移动。', '端点若都处于基线，彼此相同也无法排除短暂偏移。'),
    'boundary': ('跨分析窗', '明显的最后一次变化经过源时间 30 秒，之前另有较早变化。', '一条局部测量或窗口边界不能单独概括整个源。'),
    'absorbed': ('持续状态', '局部位移完成后在原图的环境参照内保持新布局。', '连续的邻域残差消失可能只意味着参照也采到了新状态。'),
    'repeated': ('相似事件', '只有中间一段中指定橙青板具有等向等量的位移。', '前后单方移动以及邻近背景的变化是竞争解释。'),
    'parallax': ('相对变化', '背景平移与层间偏移同时发生，局部纹理有额外变化。', '单个二维平移不能解出物理深度。'),
    'simple-approach': ('简单事件', '橙色块从较远处变为更接近青色块。', '几何接近不能证明物理接触。'),
    'independent': ('多主体', '多个纹理依次独立改变，布局在多个阶段不同。', '单次局部测量不足以构成完整前后序列。'),
}


def protocol(rows, tasks, diagnostics, output):
    by_case = {r['case']: r for r in rows}
    picked = {'basic': 'cr04-d-simple-static', 'burden': 'cr04-h-negative',
              'occluded_unknown': 'cr04-h-screen',
              'counterfactual_a': 'cr04-h-matched-joint', 'counterfactual_b': 'cr04-h-matched-split'}
    stronger = [r for r in rows if len(r['navigation']['D']['union']['role_hits']) >
                len(r['navigation']['A']['union']['role_hits'])]
    stronger = [r for r in stronger if r['case'] not in picked.values()]
    if stronger:
        picked['full_navigation'] = max(stronger, key=lambda r: (
            len(r['navigation']['D']['union']['role_hits']) - len(r['navigation']['A']['union']['role_hits']),
            r['split'] == 'holdout'))['case']
    e = [r for r in rows if r['evolution']['new_roles_in_queries']]
    if e:
        picked['evolution_unique_role'] = max(e, key=lambda r: len(r['evolution']['new_roles_in_queries']))['case']
    if 'evolution_unique_role' not in picked:
        for case, trial in diagnostics.items():
            replay = trial.get('route_replay', {})
            added = set(replay.get('new_role_pts_vs_D', []))
            if any(route['verification'] == 'verified_transition' and added.intersection(route['slot_pts'])
                   and route['owners'] == [0, 3] for route in replay.get('routes', {}).get('distributed', [])):
                picked['evolution_verified_context'] = case
                break
    if not any(key.startswith('evolution_') for key in picked):
        e = [r for r in rows if r['evolution']['requested_new_to_catalogue']]
        if e:
            picked['evolution_address_test'] = max(e, key=lambda r: len(r['evolution']['requested_new_to_catalogue']))['case']
    gap = [r for r in rows if r['gap']]
    if gap:
        r = max(gap, key=lambda r: (len(r['gap']['arms']['AMR_time']['role_hits']) -
                                  len(r['gap']['arms']['direct']['role_hits']),
                                  len(r['gap']['arms']['DACF']['role_hits']),
                                  r['gap']['duration'],
                                  len(r['gap']['time']['scoped_calculations'])))
        picked['amr_grounded_gap'] = r['case']
    public, sealed = {}, {}
    for role, case in picked.items():
        r = by_case[case]
        label, facts, competing = FACTS[r['family']]
        key = f'T{len(public)+1:02d}'
        public[key] = {'selection_reason': role, 'case': case, 'question': tasks[case]['question'],
                       'source_sha256': r['sha256'], 'visibility': 'assigned source only; any exact source PTS allowed'}
        sealed[key] = {'case': case, 'family': label, 'observable_facts': facts, 'competing_or_unknown': competing,
                       'exact_discrete_role_pts': r['role_windows'], 'ordered_roles': r['eligible_groups'],
                       'object_truth_sha256': r['rubric_digest'],
                       'observed_engineering_coverage': {m: r['navigation'][m]['union']['role_hits'] for m in MODES}}
    write(output / 'agent-protocol-public.json', {'version': 1, 'tasks': public, 'models_run': 0,
            'conditions': {'A': 'address and time', 'B': 'dimension reasons', 'C': 'measurement and roots',
                           'D': 'evolution and routes', 'E': 'separate D evidence, static/dynamic disclosure plus fallback'},
            'presentation': 'pass question and assigned opaque source alias only; hide selection_reason and evaluator files'})
    write(output / 'agent-protocol-sealed.json', {'version': 1, 'rubrics': sealed,
            'required': ['source binding', 'visible facts with original citations', 'time order',
                         'uncertainty and competing interpretation', 'irrelevant reads and costs separately'],
            'sha256_public': digest(output / 'agent-protocol-public.json')})


def export(root, score, out):
    rows = []
    tasks = {}
    for split in ('development', 'holdout'):
        rows.extend(read(score / (split + '-scored.json.gz')))
        for task in read(root / (split + '-tasks.json')):
            tasks[task['case']] = task
        copyfile(root / (split + '-counterfactual.json'), out / (split + '-counterfactual.json'))
    write(out / 'cases.json.gz', rows)
    write(out / 'summary.json', {split: summarize([r for r in rows if r['split'] == split])
                                 for split in ('development', 'holdout')})
    write(out / 'sources.json', [{k: r[k] for k in ('case', 'sha256', 'split', 'stream', 'rubric_digest')}
                                 | {'recipe': read(root / 'rubric' / (r['case'] + '.json'))['spec']} for r in rows])
    write(out / 'rubrics.json.gz', {case: read(root / 'rubric' / (case + '.json')) for case in tasks})
    write(out / 'tasks.json', sanitize(list(tasks.values()), root))
    receipts = out / 'receipts'
    matrix = out / 'matrix'
    for path in (receipts, matrix):
        path.mkdir(exist_ok=True)
    locators = {}
    supplements = {}
    for r in rows:
        case = r['case']
        hist = root / 'bundle' / case
        base = root / 'predictions' / case
        nav = root / 'query' / case / 'result.json.gz'
        raw = {'query': nav, 'binding': hist / 'binding.json', 'relation_receipt': hist / 'relations-receipt.json'}
        gap = root / 'gap' / case
        for arm in ('A','B','C','D'):
            if (base / arm / 'receipt.json').exists():
                raw['density_' + arm] = base / arm / 'receipt.json'
        if (gap / 'result.json.gz').exists():
            raw.update({'amr_query': gap / 'result.json.gz', 'amr_plan': gap / 'plan.json', 'dacf': gap / 'dacf.json'})
        additional = {}
        for replay in ('raster-replay', 'route-replay'):
            result = root / replay / case / 'result.json.gz'
            if result.exists():
                raw[replay] = result
                additional[replay] = read(result)
        if additional:
            supplement = {}
            if 'raster-replay' in additional:
                rep = additional['raster-replay']
                supplement['raster_mount'] = {arm: [
                    {'tool': x['tool'], 'status': x['value'].get('status'), 'count': x['value'].get('total'),
                     'ref': x['value'].get('result_ref')} for x in rep[arm]] for arm in ('before','after')}
            if 'route-replay' in additional:
                rep = additional['route-replay']
                chain_review = read(score / (case + '-chain-review.json.gz'))
                role_map = r['role_windows']
                d_points = {p for key, row in r['navigation']['D'].items()
                            if key == 'union' for pts in row['role_pts'].values() for p in pts}
                supplement['route_replay'] = {
                    'distributed_pts': rep['distributed_pts'], 'filtered_pts': rep['filtered_pts'],
                    'distributed_roles': {k: sorted(set(p).intersection(rep['distributed_pts'])) for k,p in role_map.items()},
                    'new_role_pts_vs_D': sorted((set(rep['distributed_pts']) - d_points) &
                                                {p for pts in role_map.values() for p in pts}),
                    'filtered_total': rep['filteredTotal'], 'routes': {
                        arm: [{'sequence_id': x['sequence_id'], **chain_review[x['sequence_id']]}
                              for x in rep[arm]] for arm in ('distributed', 'filtered')}}
            supplements[case] = supplement
        write(receipts / (case + '.json.gz'), {'original_artifact_sha256': {k: digest(f) for k,f in raw.items()},
              'runtime_products_sha256': {k: digest(hist / k) for k in ('catalog.json', 'index.json', 'manifest.json', 'wave.json',
                                                                       'routes.json', 'measurements.json.gz')},
              'receipts': sanitize({k: read(f) for k,f in raw.items()}, root)})
        for suffix in ('support', 'chain-review'):
            filename = f'{case}-{suffix}.json.gz'
            copyfile(score / filename, matrix / filename)
        locators[case] = {'receipt': f'receipts/{case}.json.gz', 'support': f'matrix/{case}-support.json.gz',
                          'evolution': f'matrix/{case}-chain-review.json.gz'}
    write(out / 'locators.json', locators)
    write(out / 'development-diagnostics.json', {case: rows for case,rows in supplements.items() if case.startswith('cr04-d-')})
    write(out / 'holdout-interface-replay.json', {case: rows for case,rows in supplements.items() if case.startswith('cr04-h-')})
    # Keep whole original pixel witnesses for the most diagnostic positive and negative examples.
    selected = ('cr04-h-matched-joint', 'cr04-h-matched-split', 'cr04-h-screen', 'cr04-h-flash', 'cr04-d-boundary',
                'cr04-d-simple-static', 'cr04-d-repeated')
    wanted = {r['case']: r for r in rows if r['case'] in selected}
    witnesses = []
    for case, r in wanted.items():
        folder = out / 'witnesses' / case
        folder.mkdir(parents=True, exist_ok=True)
        for p, sha in r['witnesses'].items():
            file = folder / (p + '.png')
            copyfile(score / 'witnesses' / case / file.name, file)
            with Image.open(file) as pic:
                assert sha256(pic.tobytes()).hexdigest() == sha
            witnesses.append({'case': case, 'source_sha256': r['sha256'], 'pts': int(p),
                              'time_base': r['stream']['time_base'], 'image': str(file.relative_to(out)),
                              'pixel_sha256': sha, 'png_sha256': digest(file),
                              'roles': [k for k,v in r['role_windows'].items() if int(p) in v]})
    write(out / 'witnesses' / 'index.json', witnesses)
    with (out / 'ablation.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('case','cohort','subset','addresses','distinct_pixels','roles','ordered',
                         'outside_slots','repeated_role_addresses','measurement_loci'))
        for r in rows:
            for combo, m in r['nomination']['combos'].items():
                writer.writerow((r['case'],r['split'],combo,m['addresses'],m.get('pixel_count'),len(m['role_hits']),
                                 len(m['ordered_groups']),m['outside_slots'],m['repeated_slot_addresses'],
                                 m.get('distinct_measurement_loci')))
    protocol(rows, tasks, supplements, out)
    checks = {
        'runtime_environment': root / 'environment.json',
        'release_output_switches': root / 'regression/result.json',
        'capability_registration': root / 'capability-check/result.json',
        'registration_burden': root / 'disclosure-burden/burden.json',
        'run_development_dense': root / 'run-development-C.json',
        'run_holdout_dense': root / 'run-holdout-C.json',
        'run_development_density': root / 'run-development-ABD.json',
        'run_holdout_density': root / 'run-holdout-ABD.json',
    }
    stage18 = root / 'stage18-regression/result.json'
    if stage18.exists():
        checks['stage18_published_original_parity'] = stage18
    history = root / 'verify-history.json'
    if history.exists():
        checks['historical_receipts'] = history
    real = root / 'capability-real/result.json'
    if real.exists():
        checks['real_dsh_registration'] = real
    elif read(checks['capability_registration']).get('real_dsh_tools_verified'):
        checks['real_dsh_registration'] = checks['capability_registration']
    write(out / 'regression.json', sanitize({k: read(f) for k,f in checks.items()}, root))
    print(len(rows), 'case rows,', len(witnesses), 'native originals', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('scored', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export(args.root.resolve(), args.scored.resolve(), args.output.resolve())
