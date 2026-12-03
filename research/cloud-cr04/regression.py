"""Check real release output switches and Stage 18 relation independence."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import cv2

from pipeline import CANDIDATE, digest, read, write

SIG = '8aa810d0c8e8063cfa592dc631b7365fe09fcddad7b6d8dd76a6509dab003890'


def channel_rows(catalogue):
    rows = defaultdict(list)
    for f in catalogue['frames']:
        for n in f['nominations']:
            rows[n['dimension_id']].append(n)
    return dict(rows)


def release_checks(root):
    archive = root / 'history'
    plugin = root / 'runtime/plugin'
    sys.path[:0] = [str(plugin / 'python'), str(plugin / 'vendor/P2_24'), str(archive / 'benchmark'), str(archive)]
    sys.path.append(str(Path(__file__).resolve().parents[1] / 'cloud-cr01'))
    import resumable
    from fixture import probe
    import stage14_scan
    assert stage14_scan.tree_identity(plugin) == SIG
    regression = root / 'regression'
    regression.mkdir(exist_ok=True)
    base_case = 'cr04-d-parallax'
    base = root / 'predictions' / base_case / 'C' / 'catalog.json'
    source = root / 'media' / base_case / 'source.mp4'
    stream, clock = probe(source)
    expected = channel_rows(read(base))
    original = resumable.scan
    summary = {}
    for disabled in sorted(expected):
        def scan(video, out, fps, limit, width, window_seconds, disabled_arg):
            assert not disabled_arg
            return original(video, out, fps, limit, width, window_seconds, (disabled,))
        folder = regression / ('drop-' + disabled)
        if folder.exists() and not (folder / 'receipt.json').exists():
            raise ValueError(f'Incomplete regression output: {folder}')
        if not folder.exists():
            with patch.object(resumable, 'scan', scan), patch.object(stage14_scan, 'peak_working_set', lambda: 0):
                stage14_scan.arm_run(plugin, source, clock, stream, 'C', folder)
        actual = channel_rows(read(folder / 'catalog.json'))
        assert disabled not in actual and actual == {d: v for d, v in expected.items() if d != disabled}
        summary[disabled] = {'removed': len(expected[disabled]), 'others_retained': sum(map(len, actual.values())),
                             'catalogue_sha256': digest(folder / 'catalog.json')}
    assert len(summary) == 6
    case = 'cr04-d-repeated'
    full = root / 'bundle' / case
    no_e = regression / 'no-evolution'
    no_e.mkdir(exist_ok=True)
    (no_e / 'manifest.json').write_bytes((full / 'manifest.json').read_bytes())
    if not (no_e / 'relations-receipt.json').exists():
        subprocess.run([sys.executable, '-B', CANDIDATE, 'relations', '--source', root / 'media' / case / 'source.mp4',
                        '--runtime', plugin, '--archive', archive, '--output', no_e, '--disable', 'E', 'spatial'],
                       check=True)
    on = read(full / 'routes.json')
    off = read(no_e / 'routes.json')
    assert on['evolution'] and not off['evolution']
    assert on['per_pts'] == off['per_pts'] and on['domains_by_pts'] == off['domains_by_pts']
    result = {'full_dense_case': base_case, 'source_sha256': digest(source), 'runtime_tree_sha256': SIG,
              'release_channel_toggles': summary, 'E_off_case': case, 'E_removed': len(on['evolution']),
              'E_off_measurements_preserved': sum(len(v) for v in on['per_pts'].values()),
              'historical_private_video_rerun': False}
    write(regression / 'result.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    release_checks(args.root.resolve())
