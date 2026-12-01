"""Execute the pinned VisuReach research AMR checks against blinded CR-01 inputs."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from fixture import probe, save
from evaluate import read, sha

PLUGIN = '53b0310372c3533941e9179b130f5ef70584f4f4'


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('plugin_repository', type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    repo = args.plugin_repository.resolve()
    export = root / 'visureach-research'
    export.mkdir(exist_ok=True)
    tar = export / 'export.tar'
    subprocess.run(['git', '-C', repo, 'archive', '--output', tar, PLUGIN], check=True)
    subprocess.run(['tar', '-xf', tar, '-C', export], check=True)
    tar.unlink()
    out = root / 'amr'
    out.mkdir(exist_ok=True)
    pulse = root / 'media/pulse-00/source.mp4'
    # Explicit source address check. The AMR plan itself comes from check.mjs.
    control = out / 'contract'
    if not (control / 'result.json').exists():
        subprocess.run(['node', export / 'research/amr/check.mjs', pulse, control, sys.executable, '700'],
                       check=True)
    check = export / 'research/dimensions/check_scan_amr.mjs'
    for case in ('pulse-00', 'approach-00', 'depart-00'):
        prediction = root / 'predictions' / case
        inputs = out / (case + '-inputs')
        inputs.mkdir(exist_ok=True)
        (inputs / 'A').mkdir(exist_ok=True)
        shutil.copyfile(prediction / 'A/receipt.json', inputs / 'A/receipt.json')
        shutil.copyfile(prediction / 'scan.json', inputs / 'base_scan.json')
        video = root / 'media' / case / 'source.mp4'
        stream, frames = probe(video)
        save(inputs / 'clock.json', {'source_sha256': sha(video), 'stream': stream, 'frames': frames})
        target = out / case
        if not (target / 'result.json').exists():
            subprocess.run(['node', check, video, inputs, target, sys.executable], check=True)
    print({p.parent.name: read(p).get('explicit_original_attachments')
           for p in out.glob('*/result.json')}, flush=True)


if __name__ == '__main__':
    main()
