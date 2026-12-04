"""Frozen CR-07 panel paths and the read-only CR-06 adapters."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CR06 = HERE.parent / 'cloud-cr06'
sys.path.insert(0, str(CR06))
from reference import read, dump, digest

STUDY = read(HERE / 'study.json')


def cohort(case):
    return 'holdout' if STUDY['cases'][case][0] == 'new' else 'exposed'


def origin_root(scratch, work, case):
    family = STUDY['cases'][case][0]
    return work / family if family == 'new' else scratch / family


def origin_path(scratch, work, case):
    return origin_root(scratch, work, case) / 'media' / case / 'source.mp4'


def measurement(scratch, work, case):
    if cohort(case) == 'holdout':
        return read(work / 'measurements' / f'{case}.json.gz')
    return read(CR06 / 'results' / 'rows' / f'{case}.json.gz')['origins']
