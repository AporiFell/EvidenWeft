"""Audit separate A, D, B propositions using the already measured original domains."""
from itertools import pairwise
from time import perf_counter

from dacf_research.prepare_inputs import read,write
from partial_modules_stage1.study import root
from partial_modules_stage6.predict import gzip_json
from partial_modules_stage7.predict import build_feature_input
from partial_modules_stage9 import ab,r1
from .materials import H,V9


def verify(worker,keys,consistent):
    if len(set(keys))!=len(keys) or len(keys)<2:
        return None
    ok,fraction,pixels,mad=worker.verify_same_pixels(keys,consistent)
    if not ok:
        return None
    return {'roots':keys,'common_pixel_fraction':fraction,'common_pixels':pixels,'mean_abs_luma_8bit':mad}


def per_sample(worker,row):
    support={}
    for tile in row['cells']:
        roots=tile['side']['a']['positive_roots'][:2]
        a=verify(worker,roots,2)
        if a:
            support[tile['cell']]=a|{'analysis_xywh':tile['analysis_xywh']}
    differences={}
    for tile in row['cells']:
        a,b=(tile['side'][key] for key in ('a','b'))
        roots=a['localized_difference_roots'][:2]
        d=verify(worker,roots,0)
        if d is None:
            continue
        other={k:v for k,v in support.items() if k!=tile['cell']}
        b_positive=verify(worker,b['positive_roots'][:2],2)
        b_diff=verify(worker,b['localized_difference_roots'][:2],0)
        both=verify(worker,roots+b['localized_difference_roots'][:2],0) if b_diff else None
        evidence=root('xd-a-domain-v10',row['source_root'],tile['analysis_xywh'],roots,
                      [[k,v['roots']] for k,v in sorted(other.items())])
        differences[tile['cell']]={'id':evidence,'A_local_support':other,'A_measurable_unexplained_difference':d,
             'D_analysis_xywh':tile['analysis_xywh'],'B_compatible':b_positive,'B_comparable_difference':b_diff,
             'B_assessability':b['availability'],'joint_difference_on_same_pixels':both,
             'kind':'XD_lead' if other else 'A_difference_without_separate_A_support'}
    return {'pts':row['pts'],'seconds':row['seconds'],'origin':row['source_root'],
            'A_cells':support,'D_cells':differences}


def audit(worker,packet,maximum_gap):
    start=perf_counter()
    original_calibration=set(packet['calibration_source_roots'])
    rows=[per_sample(worker,sample) for sample in packet['samples'] if sample['source_root'] not in original_calibration]
    by_pts={r['pts']:i for i,r in worker.bank.items()}
    two_sample=[]
    for a,b in pairwise(rows):
        if not 0<b['seconds']-a['seconds']<=maximum_gap or a['origin']==b['origin']:
            continue
        for cell in sorted(set(a['D_cells']) & set(b['D_cells'])):
            left,right=(r['D_cells'][cell] for r in (a,b))
            if any(q['kind']!='XD_lead' for q in (left,right)):
                continue
            cross_a=sorted(set(left['A_local_support'])&set(right['A_local_support']))
            # A reference must still be visible in one common cell on both independent target frames.
            if not cross_a:
                continue
            third_state=None
            if left['joint_difference_on_same_pixels'] and right['joint_difference_on_same_pixels']:
                measured=worker.pair(by_pts[a['pts']],by_pts[b['pts']],left['D_analysis_xywh'])
                third_state={'direct_original_pair':measured['root'],'state':'within_scope_two_side_third_state'
                    if measured['state']=='comparable_consistent' else 'third_state_unverified',
                    'measurement_state':measured['state'],'comparison':measured}
            two_sample.append({'id':root('xd-witnesses-v10',left['id'],right['id']),'kind':'XD_reviewed_on_two_target_frames',
                'pts':[a['pts'],b['pts']],'source_roots':[a['origin'],b['origin']],'local_candidate_roots':[left['id'],right['id']],
                'A_still_supported_cells':cross_a,'D_cell':cell,'D_analysis_xywh':left['D_analysis_xywh'],
                'distinct_from_A_and_B_on_two_samples':bool(left['joint_difference_on_same_pixels'] and right['joint_difference_on_same_pixels']),
                'third_state':third_state,'earlier_and_in_between_presence':'unknown'})
    return {'old_XD':packet['markers']['XD'],'XB_untouched':packet['markers']['XB'],
            'all_held_observations':rows,'reviewed_XD':two_sample,
            'no_XD_arm':{'retains_original_comparison_roots':True,'XB':packet['markers']['XB'],'XD':[]},
            'calibration_roots':packet['calibration_source_roots'],'elapsed_s':perf_counter()-start}


def load(name):
    folder=V9/'r1'/r1.NEW if name==r1.NEW else V9/'bound'/name
    spec=read(V9/'r1/spec.json') if name==r1.NEW else read(V9/'inputs/cases.json')[name]
    _,rows,_,_=r1.own_inputs(name,spec)
    bank,_=build_feature_input(rows,[spec['extent']],None)
    worker=r1.LocalComparison(bank.rows)
    receipts=gzip_json(V9/'r1'/f'{name}-r1-cells.json.gz')
    worker.by_root={r['root']:r for r in receipts}
    return folder, rows, worker, read(V9/'r1'/f'{name}-r1-profile.json'), receipts


def main():
    start=perf_counter()
    stage=H/'xd'
    stage.mkdir()
    for name in ('three_states',r1.NEW):
        _,_,worker,packet,prior=load(name)
        result=audit(worker,packet,.32)
        result.update({'scope':'same observed registered pixels and two non-calibration target originals',
            'reused_stage9_pair_cells':len(prior),'new_pair_cells':len(worker.measures),
            'new_direct_descriptor_pairs':len(worker.matches),'mask_products_computed':len(worker.valid_masks)})
        write(stage/f'{name}.json',result)
    write(stage/'meta.json',{'elapsed_s':perf_counter()-start,'predictor_opened_no_assessment':True})


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    main()
