"""Freeze observation plans, then independently score actual decoded originals."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import mean

import cv2
from PIL import Image

from common import STUDY, cohort, digest, dump, measurement, origin_path, origin_root, read
from analysis import point_cases
from policy import ARMS, WEIGHT_ARMS, build_plan, cell, facts, history_baseline
from reference import DIMS, published, source_frames
from replay import score, unique
import orders


def plan(scratch, work):
    history = history_baseline()
    for case in STUDY['cases']:
        doc = measurement(scratch, work, case)
        meta = read(work / 'host' / f'{case}.json.gz')
        assert doc['sha256'] == meta['source_sha256']
        result = build_plan(doc, meta, history)
        assert result['known'] == [meta['anchor_pts']]
        dump(work / 'plans' / f'{case}.json.gz', {'case': case, 'source_sha256': doc['sha256'],
             'time_base': doc['time_base'], 'plan': result})


def materialize(video, doc, selected, official, directory, labels):
    assert digest(video) == doc['sha256']
    frames, stream = source_frames(video, lambda _: {})
    assert stream['time_base'] == doc['time_base']
    registers = {frame['pts']: frame for frame in frames}
    explicit = {}
    requested = set(selected) | set(official)
    for p in sorted(requested):
        frame = registers[p]
        assert frame['rgb_sha256'] == doc['native'][str(p)]['rgb_sha256']
        data = BytesIO()
        Image.fromarray(cv2.cvtColor(frame['rgb'], cv2.COLOR_BGR2RGB)).save(data, format='PNG')
        png = data.getvalue()
        record = {'pts': p, 'frame_ordinal': frame['source_frame'], 'pixel_sha256': frame['rgb_sha256'],
                  'native_png_sha256': sha256(png).hexdigest(), 'native_png_bytes': len(png)}
        if p in official:
            record['actual_host_attachment'] = official[p]
        if p in labels:
            path = directory / doc['case'] / f'{p}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png)
            record['witness'] = {'file': str(path.relative_to(directory.parent)), 'purpose': labels[p]}
        explicit[p] = record
    return explicit


def metrics(points, doc, rubric, stable_roles, existing, roots, native):
    base = point_cases(doc['native'])
    result = score(points, rubric)
    result['new_roles'] = sorted(set(result['roles']) - existing)
    result['static_roles'] = sorted(set(result['roles']) & stable_roles)
    result['D2'] = cell(points, base['D2'])
    result['joint_D1_D2'] = cell(points, base['D1_AND_D2'])
    d1 = [p for p in points if base['D1'][p] is True]
    d2 = [p for p in points if base['D2'][p] is True]
    result['split_D1_D2'] = any(p != q for p in d1 for q in d2)
    result['changing_and_known_negative'] = bool(d2) and any(base['D2'][p] is False for p in points)
    result['distinct_completed_D2_roots'] = [ref for ref, row in roots.items() if set(row['pts']) <= set(points)]
    result['unique_D2_measurement_roots'] = len({r for p in points for r in facts(native, p)['roots']})
    result['exact_pixel_repeats'] = len(points) - len({native[p]['rgb_sha256'] for p in points})
    return result


def witnesses(case, output, rubric):
    if case not in {'cr04-d-micro', 'cr04-d-matched-split', 'cr04-d-flash', 'cr06-h-flat-interruption',
                    'cr07-h-single-transfer', 'cr07-h-staggered-transfer', 'cr07-h-double-settle',
                    'cr07-h-masked-return', 'cr07-h-tiny-reversal'}:
        return {}
    matches = output['reference_mix']['matched']
    chosen = set(output['reference_mix']['requested'])
    sample = {output['reference_mix']['requested'][0]: 'shared_initial_observation'}
    for role in matches['new_roles'][:2]:
        sample[matches['role_pts'][role][0]] = 'conditioned_new_role:' + role
    missed = next(((r, p) for r, pool in rubric['roles'].items() if not chosen.intersection(pool)
                   for p in pool[len(pool)//2:len(pool)//2+1]), None)
    if missed:
        role, address = missed
        sample[address] = 'evaluation_only_missed_role:' + role
    return sample


def redact(value, work, scratch):
    if isinstance(value, dict):
        return {k: redact(v, work, scratch) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, work, scratch) for v in value]
    if isinstance(value, str):
        return value.replace(str(work), '<CR07>').replace(str(scratch), '<scratch>')
    return value


def evaluate(scratch, work, out):
    rows = []
    runtime = published(scratch / 'cr04')
    for case, (_, references) in STUDY['cases'].items():
        doc = measurement(scratch, work, case)
        rubric = read(origin_root(scratch, work, case) / 'rubric' / f'{case}.json')
        assert rubric['sha256'] == doc['sha256']
        native = {int(p): value for p, value in doc['native'].items()}
        assert set(references) <= set(rubric['roles'])
        sealed = work / 'plans' / f'{case}.json.gz'
        packed = read(sealed)
        assert packed['source_sha256'] == doc['sha256']
        fixed = packed['plan']
        arms = fixed['arms']
        actual = sorted({p for arm in arms.values() for p in arm['requested']})
        assert all(len(a['requested']) == STUDY['images_per_arm'] for a in arms.values())
        initial = set(score(fixed['known'], rubric)['roles'])
        for entry in arms.values():
            entry['matched'] = metrics(entry['requested'], doc, rubric, set(references), initial,
                                       fixed['native_roots'], native)
            entry['pure_matched'] = metrics(unique([*fixed['known'], *entry['pure']])[:STUDY['images_per_arm']],
                                            doc, rubric, set(references), initial, fixed['native_roots'], native)
        labels = witnesses(case, arms, rubric)
        delivery_path = work / 'host' / f'{case}-delivery.json.gz'
        delivery = read(delivery_path) if delivery_path.exists() else None
        if case in STUDY['host']:
            assert delivery and delivery['metadata_attachments'] == 0
            assert actual == sorted(set(p for pts in delivery['requested_per_arm'].values() for p in pts))
        official = {int(p): x for p, x in delivery['images'].items()} if delivery else {}
        explicitly_read = materialize(origin_path(scratch, work, case), doc, [*actual, *labels], official,
                                      out / 'witnesses', labels)
        metadata = read(work / 'host' / f'{case}.json.gz')
        for row in explicitly_read.values():
            if row.get('actual_host_attachment'):
                assert row['actual_host_attachment'].startswith('sha256:')
        inventory = metrics(doc['clock'], doc, rubric, set(references), initial, fixed['native_roots'], native)
        result = {'case': case, 'cohort': cohort(case), 'source_sha256': doc['sha256'],
                  'time_base': doc['time_base'], 'plan_sha256': digest(sealed), 'clock': doc['clock'],
                  'plan': fixed, 'initial_roles': sorted(initial), 'opportunities': inventory,
                  'measured_properties': native, 'metadata': metadata, 'actual_host_delivery': delivery,
                  'explicitly_read': explicitly_read, 'matched_originals_deduplicated': len(actual),
                  'cost': {'native_kernel_calls_in_prior_context': [w['operations'] for w in doc['windows']],
                           'conditional_selector_new_vision_calls': 0,
                           'read_bytes_per_arm': {a: sum(explicitly_read[p]['native_png_bytes'] for p in v['requested'])
                                                  for a, v in arms.items()},
                           'metadata_queries': len(metadata.get('calls', [])),
                           'metadata_bytes': sum(v['rendered_bytes'] for v in metadata.get('calls', [])),
                           'amr_new_measurements': sum(len(metadata['amr'][x]['scoped_calculations'])
                                                       for x in ('time', 'space')) if metadata['amr'] else 0,
                           'dac_frozen_scan_sha256': metadata['amr']['source_scan_sha256'] if metadata['amr'] else None}}
        if row := orders.run(runtime, doc, origin_path(scratch, work, case), rubric):
            result['orders'] = row
        dump(out / 'cases' / f'{case}.json.gz', redact(result, work, scratch))
        dump(out / 'rubrics' / f'{case}.json.gz', {key: rubric[key] for key in ('sha256','roles','combinations')})
        rows.append(result)
        print(case, len(actual), 'actual originals,', sum(bool(r.get('witness')) for r in explicitly_read.values()),
              'witnesses', flush=True)
    export(out, rows)


def forecast(rows):
    pairs = []
    for row in rows:
        for item in row['plan']['calibration'].values():
            for dim, c in item['carrier_cells'].items():
                values = {'historical': c['historical'], 'video_weight': c['video']['weight'],
                          'local_weight': c['local']['weight']}
                observed = c['observed']['weight']
                if observed is not None and None not in values.values():
                    pairs.append({m: abs(v - observed) for m, v in values.items()})
    return {'common_n': len(pairs), 'mae': {m: mean(x[m] for x in pairs) if pairs else None for m in WEIGHT_ARMS}}


def panel(rows):
    fields = ('roles', 'ordered', 'new_roles', 'static_roles', 'distinct_completed_D2_roots')
    return {'clips': len(rows), 'source_addresses': sum(len(row['clock']) for row in rows),
            'actual_unique_matched_originals': sum(row['matched_originals_deduplicated'] for row in rows),
            'host_cases': sum(row['metadata']['host_tested'] for row in rows),
            'ordered_opportunities': sum(len(row['opportunities']['ordered']) for row in rows),
            'role_opportunities': sum(len(row['opportunities']['roles']) for row in rows),
            'forecast': forecast(rows),
            'arms': {a: {'images': sum(r['plan']['arms'][a]['matched']['n'] for r in rows),
                         'nonfallback': sum(r['plan']['arms'][a]['pure_matched']['n'] - 1 for r in rows),
                         'pure_ordered': sum(len(r['plan']['arms'][a]['pure_matched']['ordered']) for r in rows),
                         **{m: sum(len(r['plan']['arms'][a]['matched'][m]) for r in rows) for m in fields},
                         **{m: sum(r['plan']['arms'][a]['matched'][m]['pass'] for r in rows)
                            for m in ('D2', 'joint_D1_D2')},
                         **{m: sum(r['plan']['arms'][a]['matched'][m] for r in rows) for m in
                            ('split_D1_D2', 'changing_and_known_negative', 'exact_pixel_repeats', 'additional_addresses_same_role')}}
                     for a in ARMS},
            'orders': {r['case']: {
                k: {t: len(v) for t, v in p['output'].items()} |
                   {'new_sparse_measurement': len(p['new_sparse_measurement']),
                    'lost_native_measurement': len(p['lost_native_measurement']),
                    'roles': {t: v['roles'] for t, v in p['scored'].items()},
                    'ordered': {t: v['ordered'] for t, v in p['scored'].items()}}
                for k, p in r['orders'].items()} for r in rows if 'orders' in r}}


def export(out, rows):
    summarize = {key: panel([r for r in rows if r['cohort'] == key]) for key in ('exposed', 'holdout')}
    summarize['host_view_panel'] = panel([r for r in rows if r['metadata']['host_tested']])
    summarize['dacf_amr_panel'] = panel([r for r in rows if r['metadata']['amr']])
    summarize['witnesses'] = sum(bool(p.get('witness')) for r in rows for p in r['explicitly_read'].values())
    dump(out / 'summary.json', summarize)
    dump(out / 'witnesses' / 'index.json', [
        {'case': r['case'], 'source_sha256': r['source_sha256'], 'time_base': r['time_base'], **entry}
        for r in rows for entry in r['explicitly_read'].values() if 'witness' in entry])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('plan','score'))
    parser.add_argument('scratch', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.mode == 'plan':
        plan(args.scratch.resolve(), args.work.resolve())
    else:
        evaluate(args.scratch.resolve(), args.work.resolve(), args.out.resolve())
