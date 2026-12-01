"""Check original CR-01 score reproduction and paired independence properties."""
from itertools import chain
import argparse
from pathlib import Path
import subprocess
import sys

from fixtures import legacy
from runner import read, read_gzip, digest
from evaluate import expected_point, matched_endpoints, assess

TAILS=('approach-00','approach-00--static_tail','approach-00--motion_tail')


def prepare_tails(root):
    rows={s['name']:s for s in legacy.cases()}
    base=rows[TAILS[0]]
    for name in TAILS:
        condition=name.split('--')[1] if '--' in name else base['condition']
        if not (root/'data/media'/name/'source.mp4').is_file():
            legacy.generate(root/'data',base|{'name':name,'condition':condition})
    legacy.save(root/'data/paired-tails.json',list(TAILS))


def baseline(root):
    data=root/'data'
    fixed=read(data/'inherited-frozen.json')
    sources={}
    cores={}
    for mode in ('A','C'):
        totals=dict(roles=0,role_total=0,ordered=0,ordered_total=0)
        for case in fixed:
            lab=read(data/'rubric'/f'{case}.json')
            prediction=data/'predictions'/case/mode
            catalog=prediction/'catalog.json'
            check=read(prediction/'done.json')
            if check['inputs']['source_sha256']!=lab['sha256'] or digest(catalog)!=check['files']['catalog.json']:
                raise ValueError(case)
            pts={r['pts'] for r in read(catalog)['frames']}
            scores=assess(pts,lab)
            sources[case]=lab['sha256']
            for key in totals:
                totals[key]+=scores[key]
        cores[mode]=totals
    historical={'A':dict(roles=47,role_total=80,ordered=4,ordered_total=28),
                'C':dict(roles=54,role_total=80,ordered=5,ordered_total=28)}
    if cores!=historical:
        raise AssertionError((cores,historical))
    old_holdout=read(data/'inherited-independent.json')
    r0=dict(eligible=0,pairs_with_output=0,strict_pairs=0,other_output_pairs=0)
    for case in old_holdout:
        lab=read(data/'rubric'/f'{case}.json')
        labels={r['pts']:r for r in lab['frames']}
        prediction=data/'predictions'/case/'R'
        check=read(prediction/'done.json')
        if check['inputs']['source_sha256']!=lab['sha256'] or digest(prediction/'relations.json')!=check['files']['relations.json']:
            raise ValueError(case)
        for pair in read(prediction/'relations.json')['points']:
            wanted=expected_point(labels,*pair['pts'])
            if wanted not in ('approach','separation'):
                r0['other_output_pairs']+=bool(pair['measurements'])
                continue
            r0['eligible']+=1
            r0['pairs_with_output']+=bool(pair['measurements'])
            r0['strict_pairs']+=any(m['change']==wanted and matched_endpoints(m,labels,pair['pts'])
                                    for m in pair['measurements'])
    if r0!=dict(eligible=194,pairs_with_output=149,strict_pairs=7,other_output_pairs=43):
        raise AssertionError(r0)
    return {'fixed_count':len(fixed),'A_C':cores,'source_hashes':sources,'R0_exposed_count':len(old_holdout),'R0':r0}


def other_axes(root):
    base='approach-00'
    runtime=root/'data/runtime/plugin/python/index_video.py'
    video=root/f'data/media/{base}/source.mp4'
    check=root/'d1-off'
    verified=[]
    for suffix,disable in (('all',[]),('no-D1',['--disable-dimensions','D1'])):
        out=check/suffix
        out.mkdir(exist_ok=True,parents=True)
        subprocess.run([sys.executable,'-B',runtime,'--video',video,'--out',out,*disable],
                       check=True,stdout=subprocess.DEVNULL)
        rows=read(out/'catalog.json')['frames']
        verified.append(list(chain.from_iterable(r['nominations'] for r in rows)))
    kept=[r for r in verified[0] if r['dimension_id']!='D1']
    assert kept==verified[1] and len(kept)<len(verified[0])
    assessed=read(root/'evidence-inherited-review-near.json')
    no_d1=next(x for x in assessed if x['case']==base)
    assert no_d1['natural_catalog']['A']['exact_old_reasons_preserved']
    assert no_d1['projection_contract']['old_reasons_preserved']
    assert no_d1['projection_contract']['relation_queries']
    return {'D1_output_removals':len(verified[0])-len(kept),'other_reason_count':len(kept),
            'other_reasons_exact':True,'R4_input_uses_no_D1_or_identity':True,
            'existing_root_contract_passed':True}


def metamorphic(root):
    from relation import decode
    import numpy as np
    cases=[]
    doc=read_gzip(root/'runs/near'/TAILS[0]/'comparison.json.gz')
    video=root/'data/media'/TAILS[0]/'source.mp4'
    stream,clock=legacy.probe(video)
    original=decode(video,stream,clock)
    before={tuple(r['pts']):r for r in doc['comparisons']}
    for name in TAILS[1:]:
        video=root/'data/media'/name/'source.mp4'
        stream,clock=legacy.probe(video)
        appended=decode(video,stream,clock)
        assert np.array_equal(original,appended[:len(original)])
        variant=read_gzip(root/'runs/near'/name/'comparison.json.gz')
        after={tuple(r['pts']):r for r in variant['comparisons']}
        assert set(before)<=after.keys()
        for pts,first in before.items():
            second=after[pts]
            assert all(first[k]==second[k] for k in ('correspondence','groups','arms','reference'))
        cases.append({'case':name,'prefix_native_frames_equal':len(original),'prefix_comparisons_equal':len(before)})
    boundary=read_gzip(root/'runs/scale/boundary-00/comparison.json.gz')
    pairs=[s for s in boundary['comparisons'] if s['pts'][0]<=30000<=s['pts'][1]]
    assert all(int(s['seconds'][0]//30)==int(s['seconds'][1]//30) for s in boundary['comparisons'])
    return {'tails':cases,'boundary_pair_receipts':len(boundary['comparisons']),
            'intervals_touching_30000':[r['pts'] for r in pairs],'no_cross_window':True}


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('action',choices=['prepare-tails','baseline','independent','metamorphic'])
    args=cli.parse_args()
    root=args.root.resolve()
    if args.action=='prepare-tails':
        prepare_tails(root)
    elif args.action=='baseline':
        legacy.save(root/'baseline-replay.json',baseline(root))
    elif args.action=='independent':
        legacy.save(root/'independence-regression.json',other_axes(root))
    else:
        legacy.save(root/'metamorphic-regression.json',metamorphic(root))
    print(args.action,'passed',flush=True)
