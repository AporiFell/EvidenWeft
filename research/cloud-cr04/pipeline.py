"""Build source-bound Stage 18 bundles from the frozen CR-01 dense arm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CR01 = HERE.parent / 'cloud-cr01'
CANDIDATE = HERE.parent / 'stage18' / 'candidate.py'
PRODUCTS = ('catalog.json', 'index.json', 'manifest.json', 'wave.json', 'routes.json')
DENSITY_CASES = ('micro', 'flash', 'relay', 'screen', 'boundary', 'simple-approach')
LIMIT_SPATIAL = ('micro', 'flash', 'relay', 'screen', 'boundary', 'absorbed')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    pending.replace(path)


def digest(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def bundle(root, case):
    sys.path.insert(0, str(root / 'runtime/plugin/python'))
    from navigation import build
    work = root / 'predictions' / case
    dense = work / 'C'
    catalogue = read(dense / 'catalog.json')
    receipt = read(dense / 'receipt.json')
    source = root / 'media' / case / 'source.mp4'
    src = catalogue['source']
    addresses = set(receipt['catalogue_pts'])
    out = root / 'bundle' / case
    out.mkdir(parents=True, exist_ok=True)
    enabled = {'R0', 'R3', 'R4', 'E'}
    if any(case.endswith('-' + scene) for scene in LIMIT_SPATIAL):
        enabled.add('spatial')
    recipe = digest(CANDIDATE)
    expected = {'version': 1, 'source_sha256': digest(source), 'research_binding_sha256': recipe}
    lock = out / 'binding.json'
    if lock.exists():
        before = read(lock)
        assert all(before[k] == v for k, v in expected.items())
        assert all(digest(out / k) == v for k, v in before['files'].items())
        return
    assert src['sha256'] == expected['source_sha256']
    shutil.copyfile(dense / 'catalog.json', out / 'catalog.json')
    shutil.copyfile(dense / 'index.json', out / 'index.json')
    pool = []
    for row in receipt['pool']:
        frame = f'{src["sha256"]}:{row["source_frame"]}:{row["pts"]}:{src["time_base"]}'
        pool.append(row | {'seconds': row['t'], 'frame_id': frame, 'in_catalog': row['pts'] in addresses})
    assert len(pool) == src['source_frame_count']
    fps = 1 / np.median(np.diff([p['seconds'] for p in pool]))
    wave = build(catalogue['frames'], src, {'sampling': {'fps': fps}})
    write(out / 'wave.json', wave)
    manifest = {'video_sha256': src['sha256'], 'video_path': str(source), 'bytes': source.stat().st_size,
                **{k: src[k] for k in ('probe', 'time_base', 'start', 'end', 'source_frame_count')},
                'duration_seconds': src['end'] - src['start'], 'sampled_frame_count': len(pool),
                'catalog_frame_count': len(catalogue['frames']), 'pool': pool,
                'catalog_path': str(out / 'catalog.json'), 'wave_path': str(out / 'wave.json'),
                'index_path': str(out / 'index.json'), 'analysis_path': str(dense / 'checkpoints'),
                'sampling': {'kind': 'all_real_pts', 'fps': None, 'downgrade': None}, 'disabled_dimensions': []}
    write(out / 'manifest.json', manifest)
    for filename in ('routes.json', 'measurements.json.gz', 'relations-receipt.json'):
        (out / filename).unlink(missing_ok=True)
    with (out / 'candidate.log').open('w') as log:
        subprocess.run([sys.executable, '-B', CANDIDATE, 'relations', '--source', source,
                        '--runtime', root / 'runtime/plugin', '--archive', root / 'history', '--output', out,
                        '--disable', *sorted({'spatial', 'E', 'R0', 'R3', 'R4'} - enabled)],
                       check=True, stdout=log, stderr=subprocess.STDOUT, env=os.environ | {
                           'PYTHONHASHSEED': '0', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})
    write(lock, expected | {'files': {name: digest(out / name) for name in PRODUCTS},
                            'seconds': read(dense / 'done.json')['wall_seconds']})
    print(case, read(out / 'relations-receipt.json'), flush=True)


def main(root, split, phase, jobs):
    cases = read(root / f'{split}.json')
    if phase in ('density', 'dense'):
        cmd = [sys.executable, '-B', CR01 / 'run.py', root, '--suite', split, '--jobs', str(jobs), '--modes']
        if phase == 'dense':
            subprocess.run([*cmd, 'C'], check=True)
        else:
            subset = [case for case in cases if any(case.endswith('-' + scene) for scene in DENSITY_CASES)]
            subprocess.run([*cmd, 'A', 'B', 'D', '--select', *subset], check=True)
        return
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        list(executor.map(lambda case: bundle(root, case), cases))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('split', choices=('development', 'holdout'))
    parser.add_argument('phase', choices=('dense', 'density', 'bundle'))
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    main(args.root.resolve(), args.split, args.phase, args.jobs)
