"""Frozen release dimension cut-outs and matched source perturbations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from evaluate import catalog, read
from fixture import probe, save
from relation import decode


def dimensions(root):
    runtime = root / 'runtime/plugin/python/index_video.py'
    result = root / 'dimension-check'
    result.mkdir(exist_ok=True)

    def reasons(rows):
        return sorted((row['pts'], json.dumps(r, sort_keys=True))
                      for row in rows for r in row['nominations'])

    outcomes = {}
    for case, options in {'approach-00': ('all','D1','D2','D3','D4','D5','D6'),
                          'camera-00': ('all','D4')}.items():
        raw = reasons(catalog(root, case, 'A'))
        video = root / f'media/{case}/source.mp4'
        outcomes[case] = {}
        for dim in options:
            control = result / case / dim
            control.mkdir(parents=True, exist_ok=True)
            args = [sys.executable, '-B', runtime, '--video', video, '--out', control]
            if dim != 'all':
                args += ['--disable-dimensions', dim]
            subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
            tested = reasons(read(control / 'catalog.json')['frames'])
            predicted = [r for r in raw if json.loads(r[1])['dimension_id'] != dim]
            if tested != predicted:
                raise AssertionError(f'Changes outside channel for {case} {dim}')
            outcomes[case][dim] = {'remaining': len(tested), 'removed': len(raw)-len(tested)}
        if case == 'camera-00' and outcomes[case]['D4']['removed'] == 0:
            raise AssertionError('Expected non-empty D4 control')
    save(result / 'report.json', outcomes)


def controls(root):
    def pixels(name):
        video = root / 'media' / name / 'source.mp4'
        stream, clock = probe(video)
        return clock, decode(video, stream, clock)

    def event_receipt(name):
        return read(root / 'rubric' / (name+'.json'))

    def relevant(name, arm, limit):
        status = root / 'predictions' / name / arm / 'done.json'
        if not status.exists():
            return None
        rows = catalog(root, name, arm)
        return {f['source_frame']: sorted({r['dimension_id'] for r in f['nominations']})
                for f in rows if f['source_frame'] < limit}

    records = []
    for pair in read(root / 'control-pairs.json'):
        base, variant = pair['base'], pair['variant']
        clock_a, a = pixels(base)
        clock_b, b = pixels(variant)
        limit = min(len(a), len(b))
        prefix = int(np.flatnonzero(np.any(a[:limit] != b[:limit], axis=(1,2,3)))[0]) if np.any(a[:limit] != b[:limit]) else limit
        expected = pair['prefix_pixels_expected_identical']
        if expected and np.array_equal(a[:limit], b[:limit]) is False:
            raise AssertionError(f'Unexpected prefix raster change for {variant}')
        receipt = event_receipt(base)
        sources = {r['pts']: r['frame'] for r in receipt['frames']}
        event = [sources[p] for key in receipt['event_roles'] for p in receipt['roles'][key]]
        compare_limit = min(limit, max(event, default=18) + 4)
        arms = {}
        for arm in ('A','C'):
            first = relevant(base, arm, compare_limit)
            second = relevant(variant, arm, compare_limit)
            if first is not None and second is not None:
                shifts = {i for i in set(first) | set(second) if first.get(i) != second.get(i)}
                arms[arm] = {'changed_prefix_addresses': sorted(shifts),
                             'base_prefix_count': len(first), 'variant_prefix_count': len(second),
                             'change_by_dimension': dict(Counter(d for i in shifts for d in
                                 set(first.get(i, [])) ^ set(second.get(i, [])))),
                             'event_frames': event,
                             'base_event_frames_nominated': sorted(set(event) & set(first)),
                             'variant_at_base_event_frames_nominated': sorted(set(event) & set(second))}
        records.append(pair | {'identical_prefix_frames': prefix, 'compared_prefix_frames': limit,
                               'clock_equal_on_prefix': [r['pts'] for r in clock_a[:limit]] ==
                                                        [r['pts'] for r in clock_b[:limit]],
                               'catalogue_comparison': arms})
    save(root / 'control-results.json', records)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('mode', choices=['dimensions', 'controls'])
    args = cli.parse_args()
    {'dimensions': dimensions, 'controls': controls}[args.mode](args.root.resolve())
