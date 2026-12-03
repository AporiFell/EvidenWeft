"""Commit exact retrieval, fixture and assessment code before the new cohort is rendered."""
import argparse
from hashlib import sha256
from pathlib import Path

from replay import read, dump

HERE = Path(__file__).resolve().parent
SOURCES = ('method.json','fixtures_new.py','runtime.mjs','views.mjs','scopes.mjs','evaluate.py','replay.py','warm.py')


def seal():
    return {'inputs':read(HERE/'method.json')['versions'],
            'files':{p:sha256((HERE/p).read_bytes()).hexdigest() for p in SOURCES}}


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    lock=HERE/'evaluation-lock.json'
    if args.write:
        dump(lock,seal())
    else:
        assert read(lock)==seal(), 'CR-05 code or evaluation lock changed'
