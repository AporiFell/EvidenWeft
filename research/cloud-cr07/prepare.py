"""Prepare source-bound inputs without reading scoring rubrics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from common import CR06, HERE, STUDY, cohort, digest, dump, measurement, origin_path, origin_root
from policy import anchor_pts
from reference import one


def measure(scratch, work, case):
    path = origin_path(scratch, work, case)
    frozen = origin_root(scratch, work, case) / 'predictions' / case / 'C'
    one(scratch / 'cr04', work, case, path, frozen, 'holdout')


def prepare(scratch, work, jobs):
    work.mkdir(parents=True, exist_ok=True)
    held = [case for case in STUDY['cases'] if cohort(case) == 'holdout']
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        list(executor.map(measure, [scratch] * len(held), [work] * len(held), held))
    tasks = []
    for case in STUDY['cases']:
        root = origin_root(scratch, work, case)
        video = origin_path(scratch, work, case)
        doc = measurement(scratch, work, case)
        assert doc['sha256'] == digest(video)
        assert doc['time_base'] == '1/1000'
        measured = (work / 'measurements' if case in held else CR06 / 'results' / 'rows') / f'{case}.json.gz'
        native = {int(p): f for p, f in doc['native'].items()}
        tasks.append({'case': case, 'source': str(video), 'root': str(root), 'measurement': str(measured),
                      'source_sha256': doc['sha256'], 'anchor_pts': anchor_pts(native)})
    dump(work / 'input.json', tasks)


def bundles(scratch, work):
    cr04 = HERE.parent / 'cloud-cr04'
    sys.path.insert(0, str(cr04))
    from pipeline import bundle
    for case in sorted(set(STUDY['host']) | set(STUDY['dacf_amr'])):
        bundle(origin_root(scratch, work, case), case)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scratch', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--jobs', default=3, type=int)
    parser.add_argument('--bundles', action='store_true')
    args = parser.parse_args()
    if args.bundles:
        bundles(args.scratch.resolve(), args.work.resolve())
    else:
        prepare(args.scratch.resolve(), args.work.resolve(), args.jobs)
