"""Authenticate fixtures, predicates, selection, and scoring before holdout generation."""
import argparse
from pathlib import Path

from reference import digest, read, dump, PINS

HERE=Path(__file__).resolve().parent
FILES=('method.json','reference.py','analysis.py','requirement.py','fixtures_new.py','lock.py')


def seal():
    return {'versions':PINS,'recipes':{p:digest(HERE/p) for p in FILES}}


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    path=HERE/'evaluation-lock.json'
    if args.write:
        dump(path,seal())
    else:
        assert read(path)==seal(),'CR-06 protocol drift'
