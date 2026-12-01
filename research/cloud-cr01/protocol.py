"""Freeze source, rules, metric and split before opening independent holdout."""
import argparse
from hashlib import sha256
from pathlib import Path

from fixture import cases, save
from evaluate import read, sha

HERE = Path(__file__).resolve().parent
INPUTS = ('fixture.py', 'controls.py', 'run.py', 'relation.py', 'evaluate.py', 'prepare.sh')
ENDPOINTS = {'time': 'ordered strict source PTS', 'bands': [4, 8, 12, 16, 24],
             'point_match': 'direction and actor+target supports at both endpoints; visible target >=0.6',
             'adoption': 'require positive relation specificity on paired negatives and stable coverage gain on holdout; report overlaps and abstention separately',
             'exposure': 'pilot and development may be inspected; holdout summarized after frozen prediction'}


def manifest():
    spec = list(cases())
    return {'version': 1, 'source': {name: sha(HERE / name) for name in INPUTS},
            'split_sha256': sha256(str(spec).encode()).hexdigest(),
            'templates': spec, 'criteria': ENDPOINTS}


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action', choices=['freeze', 'verify'])
    args = cli.parse_args()
    lock = HERE / 'protocol-lock.json'
    if args.action == 'freeze' and not lock.exists():
        save(lock, manifest())
    if read(lock) != manifest():
        raise SystemExit('Candidate or rubric protocol drift')
    print('Candidate and split lock verified', sha(lock))
