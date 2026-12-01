"""A separate source/rubric lock verified before generating new holdout pixels."""
import argparse
from hashlib import sha256
import json

from fixtures import HERE, specs, legacy

SOURCES=('fixtures.py','cohorts.json','runner.py','structure.py','measure.py','review.py','evidence.py')
PROTOCOL={
    'old_scores':'Use frozen CR-01 scoring for R0 matched target, without treating other geometry as false.',
    'open_support':'Verify native patch agreement and per-layer projected support at both ends, then class and scope.',
    'r5':'Consider a combination only if useful independently audited roots do not decrease and useful share of auditable outputs increases over R3 on new holdout, with no material extreme scene regression.',
    'nominations':'Separate natural address coverage and independently audited useful roots. Preserve old reasons.',
    'scopes':'Keep unchanged camera/projection explanations as redundant when they give no new visual support.',
    'material_regression':'More than one half of a heldout template’s useful comparison roots lost against R3.',
}


def identity():
    return {'version':2,
            'pre_review_amendment':'Convert NumPy boolean to JSON-native bool; no decision or prediction change.',
            'prior_lock_sha256':'292d9c2c33e51b3a2c86277b58564799446cf0fadb6a28506e1d9181ecfd3592','files':{name:sha256((HERE/name).read_bytes()).hexdigest() for name in SOURCES},
            'new_specifications':list(specs()),'protocol':PROTOCOL}


def verify():
    lock=HERE/'holdout-lock.json'
    if not lock.is_file() or identity()!=json.loads(lock.read_text()):
        raise ValueError('Freeze candidate and independent rubric before generating or evaluating holdout')
    return sha256(lock.read_bytes()).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['create','verify'])
    args=parser.parse_args()
    lock=HERE/'holdout-lock.json'
    if args.action=='create' and not lock.exists():
        legacy.save(lock,identity())
    print('CR-02 frozen candidate/rubric',verify())
