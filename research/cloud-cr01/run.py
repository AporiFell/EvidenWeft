"""Real released D1-D6, instrumented via the archived Stage 14 runner."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from fixture import probe, save

HERE = Path(__file__).resolve().parent
ARMS = 'ABCTD'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def signature(root, source, mode):
    recipes = ['run.py', 'fixture.py']
    if mode in ('M', 'R'):
        recipes.append('relation.py')
    return {'source_sha256': sha(source), 'algorithm': '5574ccdae650d66c6c9a3977960c28120fcae67d',
            'runtime': '8aa810d0c8e8063cfa592dc631b7365fe09fcddad7b6d8dd76a6509dab003890',
            'recipes': {name: sha(HERE / name) for name in recipes}, 'mode': mode,
            'environment': read(root / 'environment.json')}


def worker(root, name, mode):
    import cv2
    cv2.setNumThreads(1)
    video = root / 'media' / name / 'source.mp4'
    dest = root / 'predictions' / name / mode
    lock = dest / 'done.json'
    expected = signature(root, video, mode)
    if lock.exists():
        status = read(lock)
        if status['inputs'] == expected and all(sha(dest / p) == digest for p, digest in status['files'].items()):
            return
        raise ValueError(f'Checkpoint drift: {lock}. Use a new output directory or selectively remove stale checkpoints.')
    if dest.exists():
        # Stage 14's wrapper changes the source signature for C/T/D and cannot
        # safely resume intra-arm. Only a validated video/arm checkpoint is reused.
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    stream, rows = probe(video)
    if mode in ('M', 'R'):
        from relation import predict
        predict(root, video, stream, rows, dest, mode)
        artifacts = ('receipt.json', 'relations.json')
    else:
        runtime = root / 'runtime' / 'plugin'
        historical = root / 'history'
        sys.path[:0] = [str(runtime / 'python'), str(runtime / 'vendor/P2_24'), str(historical / 'benchmark')]
        sys.path.append(str(historical))
        from stage14_scan import arm_run, low_level, inspection_ranges, tree_identity
        from p1.core import Parameters
        from v05.engine import CFG
        if tree_identity(runtime) != expected['runtime']:
            raise ValueError('Frozen runtime tree SHA-256 mismatch')

        selected = None
        if mode == 'D':
            a_folder = dest.parent / 'A'
            if not (a_folder / 'done.json').exists():
                raise ValueError('D requires completed A for its coarse pool')
            coarse = [r['source_frame'] for r in read(a_folder / 'receipt.json')['pool']]
            scan = low_level(video, stream, rows, CFG['width'], Parameters())
            ranges = inspection_ranges(scan['edges'], coarse, rows)
            save(dest.parent / 'scan.json', scan | {'investigation_ranges': ranges})
            selected = set(coarse)
            for edge in scan['edges']:
                if edge['cues']:
                    selected.update(edge['source_indices'])
        import stage14_scan
        with patch.object(stage14_scan, 'peak_working_set', lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024):
            arm_run(runtime, video, rows, stream, mode, dest, selected)
        artifacts = ('receipt.json', 'catalog.json', 'index.json')
        if mode == 'D':
            artifacts += ('../scan.json',)
    total_bytes = sum(p.stat().st_size for p in dest.rglob('*') if p.is_file())
    save(lock, {'inputs': expected, 'files': {p: sha(dest / p) for p in artifacts},
                'wall_seconds': perf_counter() - started,
                'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                'peak_child_rss_bytes': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
                'retained_bytes': total_bytes})


def run(args):
    import cv2
    import numpy
    import PIL
    root = args.root.resolve()
    environment = {'python': platform.python_version(), 'platform': platform.platform(),
                   'numpy': numpy.__version__, 'opencv': cv2.__version__, 'pillow': PIL.__version__,
                   'hash_seed': 0, 'opencv_worker_threads': 1}
    for program in ('ffmpeg', 'ffprobe'):
        environment[program] = subprocess.check_output([program, '-version'], text=True).splitlines()[0]
    save(root / 'environment.json', environment)
    names = read(root / f'{args.suite}.json')
    if args.select:
        missing = set(args.select) - set(names)
        if missing:
            raise ValueError(f'Cases outside suite: {sorted(missing)}')
        names = args.select
    env = os.environ | {'PYTHONHASHSEED': '0', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}

    def case(name):
        records = {}
        for mode in args.modes:
            command = [sys.executable, '-B', str(HERE / 'run.py'), str(root), '--worker', name, mode]
            log = root / 'logs' / name / f'{mode}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            try:
                with log.open('w') as out:
                    rc = subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=1800).returncode
            except subprocess.TimeoutExpired:
                rc = -1
            records[mode] = 'passed' if rc == 0 else f'failed:{rc}'
            if rc:
                print(name, mode, records[mode], log, flush=True)
        return name, records

    plan = root / f'run-{args.suite}-{"".join(args.modes)}.json'
    outcomes = {name: {mode: 'pending' for mode in args.modes} for name in names}
    save(plan, outcomes)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for name, records in pool.map(case, names):
            outcomes[name] = records
            save(plan, outcomes)
            print(name, records, flush=True)
    return int(any(v != 'passed' for row in outcomes.values() for v in row.values()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('--suite', default='pilot')
    cli.add_argument('--modes', nargs='+', choices=list(ARMS) + ['M', 'R'], default=list(ARMS))
    cli.add_argument('--select', nargs='+')
    cli.add_argument('--jobs', type=int, default=3)
    cli.add_argument('--worker', nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        worker(args.root, *args.worker)
    else:
        sys.exit(run(args))
