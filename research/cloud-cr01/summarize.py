"""Export compact sufficient statistics, independent of workspace paths."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import shutil
from statistics import median

from evaluate import read
from fixture import save
from protocol import manifest


def total(items):
    keys = ('roles', 'role_total', 'ordered', 'ordered_total')
    return {k: sum(x[k] for x in items) for k in keys}


def summarize(cases):
    arms = defaultdict(list)
    curves = defaultdict(lambda: defaultdict(list))
    strata = defaultdict(lambda: defaultdict(list))
    conditions = defaultdict(lambda: defaultdict(list))
    for case in cases:
        for row in case['rows']:
            arms[row['arm']].append(row)
            if 'natural' in row:
                strata[row['scene']][row['arm']].append(row)
                conditions[case['spec']['condition']][row['arm']].append(row)
        for n, row in case['curves'].items():
            for method, scores in row.items():
                curves[n][method].append(scores)

    def combine(rows):
        summary = {'cases': len(rows), 'source_frames': sum(x['source_frames'] for x in rows),
                   'analysis_rasters': sum(x['analysis_rasters'] for x in rows),
                   'extra_full_scan_rasters': sum(x.get('full_scan_rasters',0) for x in rows),
                   'nominator_calls': sum(x['nomination_calls'] for x in rows),
                   'neighbor_registrations': sum(x['neighborhood_attempts'] for x in rows),
                   'adjacent_measurements': sum(x['adjacent_pairs'] for x in rows),
                   'process_peak_rss_bytes': max(x['cost']['peak_rss_bytes'] for x in rows),
                   'child_peak_rss_bytes': max(x['cost']['peak_child_rss_bytes'] for x in rows),
                   'retained_bytes': sum(x['cost']['retained_bytes'] for x in rows),
                   'wall_s_sum': round(sum(x['cost']['wall_seconds'] for x in rows), 3),
                   'median_case_wall_s': round(median(x['cost']['wall_seconds'] for x in rows), 3)}
        if 'natural' in rows[0]:
            levels = ('event_roles_hit_by_dimension','event_measurement_states','dimension_catalog_frames','root_overlap')
            summary |= {'catalog_frames': sum(x['natural_count'] for x in rows),
                        'natural': total([x['natural'] for x in rows]),
                        'sample': total([x['sample'] for x in rows]),
                        'event_sampled_pts': sum(len(x['sampled_event_pts']) for x in rows),
                        'event_retained_pts': sum(len(x['nominated_event_pts']) for x in rows),
                        'event_source_pts': sum(len(x['event_points']) for x in rows),
                        'first_failure': dict(Counter(x['first_failure'] for x in rows if 'first_failure' in x)),
                        'dimension_marginal_roles': {d: sum(x['natural']['roles']-x['without_dimension'][d]['roles']
                                                           for x in rows) for d in rows[0]['without_dimension']},
                        'dimension_marginal_ordered': {d: sum(x['natural']['ordered']-x['without_dimension'][d]['ordered']
                                                             for x in rows) for d in rows[0]['without_dimension']}}
        else:
            levels = ('structured','diagnostics','operations','abstentions','relations')
            summary['projected'] = total([x['projected'] for x in rows])
        for key in levels:
            c = Counter()
            for row in rows:
                c.update(row.get(key,{}))
            summary[key] = dict(c)
        return summary

    return {'cases': len(cases),
            'arms': {arm: combine(rows) for arm,rows in arms.items()},
            'by_scene': {scene:{arm:combine(rows) for arm,rows in study.items()} for scene,study in strata.items()},
            'by_condition': {c:{arm:combine(rows) for arm,rows in study.items()} for c,study in conditions.items()},
            'selection': {n:{name: ({'cases':len(items)} | (total(items) if name != 'oracle_bound' else
                         {k:sum(x[k] for x in items) for k in items[0]})) for name,items in views.items()}
                         for n,views in curves.items()}}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('export', type=Path)
    args = cli.parse_args()
    root, out = args.root.resolve(), args.export.resolve()
    out.mkdir(parents=True, exist_ok=True)
    suites = {}
    for file in sorted((root/'scores').glob('*.json')):
        name = file.stem
        doc = read(file)
        suites[name] = summarize(doc['cases']) | {'missing': doc['missing_A_or_selection']}
        with (out / (name+'-scores.json.gz')).open('wb') as raw:
            with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as f:
                f.write(file.read_bytes())
        (out / (name+'-scores.csv')).write_text(file.with_suffix('.csv').read_text())
    results = {'environment': read(root/'environment.json'), 'suites': suites,
               'protocol_version': manifest()['version'], 'calculation_cost_per_process': True}
    save(out/'summary.json', results)
    for source in [root/'control-results.json', root/'domain-results.json', root/'window-shift-results.json', root/'dimension-check/report.json', *sorted((root/'amr').glob('*/result.json'))]:
        if not source.exists():
            continue
        prefix = source.parent.name+'-' if source.name in ('result.json','report.json') else ''
        shutil.copyfile(source, out/(prefix+source.name))
    coverage = {}
    reported = {}
    for run in sorted(root.glob('run-*.json'), key=lambda p: p.stat().st_mtime):
        for case, statuses in read(run).items():
            reported.setdefault(case, {}).update(statuses)

    def status(case, arm):
        if (root/'predictions'/case/arm/'done.json').exists():
            return 'completed'
        return reported.get(case, {}).get(arm, 'unrun')
    for name, suite in [('pilot', 'pilot'), ('core', 'core'), ('frozen', 'frozen'), ('independent', 'independent'),
                        ('controls', 'controls'), ('screen', 'screen'), ('full_matrix', 'all')]:
        suite_path = root / (suite+'.json')
        expected = read(suite_path) if suite_path.exists() else [spec['name'] for spec in manifest()['templates']]
        design = 'A' if suite=='screen' else 'AC' if suite=='controls' else 'ACMR' if suite in ('frozen','independent') else 'ABCTDMR'
        coverage[name] = {case: {arm: status(case, arm) for arm in design} for case in expected}
    save(out/'coverage-manifest.json', coverage)


if __name__ == '__main__':
    main()
