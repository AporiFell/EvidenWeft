"""Freeze source, grading and output selection before rendering the new holdout."""
import argparse
from hashlib import sha256
import json

from media import HERE,specs,PANEL,legacy

FILES=('media.py','domains.py','evolution.py','experiment.py','audit.py','nomination.py','panel.py','protocol.py')


def contents():
    return {'version':1,'cr02':'b041c76c49bf9dfe3843d4d4313446313c270641',
            'files':{p:sha256((HERE/p).read_bytes()).hexdigest() for p in FILES},
            'historical_panel':{k:list(v) for k,v in PANEL.items()},
            'holdout_cases':list(specs('holdout')),
            'criteria':
              {'domain':'Consider adoption only if helpful observations increase over R3 on matched roots without increased association errors.',
               'evolution':'Independent native support on all traversed source frames. Both structures visible in the paired rendering at evaluated addresses. 4px comparative relative-vector change for counterfactual evidence.',
               'catalogue':'Score installed baseline and independent additive arms against identical address rubric. Candidate selection cannot access independent audit or truth.',
               'historical_exposure':'All CR-01/CR-02 cases in panel are exposed. Original denominators and caches preserved.',
               'equivalence':'Same source and pair of PTS, independently supported layers, class, scoped displacement, and both endpoint positions at 5px/9px. Complete-link with fixed arm ordering.'}}


def verify():
    target=HERE/'protocol-lock.json'
    if not target.is_file() or json.loads(target.read_text())!=contents():
        raise ValueError('CR-03 protocol or scored source changed')
    return sha256(target.read_bytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('freeze','verify'))
    args=p.parse_args()
    target=HERE/'protocol-lock.json'
    if args.action=='freeze' and not target.exists():
        legacy.save(target,contents())
    print(verify(),flush=True)
