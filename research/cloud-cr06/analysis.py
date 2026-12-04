"""Cross-sampling matrices, disjoint forecasts and matched evidence selection."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from reference import DIMS, THEORY, CARRIERS, read, dump, unique
from replay import score

ATTRIBUTES=(*DIMS,'D1_AND_D2','D1_OR_D2')
BUDGET=6
ARMS=('S0','S1','S2','S3','S4','S5','direct')


def count(pts, values, roots=None):
    pts=list(dict.fromkeys(pts))
    passed=[p for p in pts if values[p] is True]
    failed=[p for p in pts if values[p] is False]
    unknown=[p for p in pts if values[p] is None]
    n=len(pts)
    return {'n':n,'pass':len(passed),'fail':len(failed),'unknown':len(unknown),
            'weight':len(passed)/n if n else None,
            'interval':[len(passed)/n,(len(passed)+len(unknown))/n] if n else None,
            'passed_pts':passed,'failed_pts':failed,'unknown_pts':unknown,
            **({'context_roots':sorted({r for p in pts for r in roots[p]})} if roots is not None else {})}


def compose(a,b,name):
    options = (a,b)
    if name=='and':
        return False if False in options else True if all(v is True for v in options) else None
    return True if True in options else False if all(v is False for v in options) else None


def point_cases(points):
    out={d:{int(p):row['properties'][d]['value'] for p,row in points.items()} for d in DIMS}
    for name in ('AND','OR'):
        out[f'D1_{name}_D2']={p:compose(out['D1'][p],out['D2'][p],name.lower()) for p in out['D1']}
    return out


def roots(points,d):
    properties=('D1','D2') if '_' in d else (d,)
    return {int(p):[row['scope']+'|'+r for k in properties for r in row['properties'][k]['roots']]
            for p,row in points.items()}


def wall_scope(pools,native):
    nativemap={int(p):row for p,row in native.items()}
    begin,end=(nativemap[p]['clock'][1] for p in (min(nativemap),max(nativemap)))
    phase={p:min(3,int((row['clock'][1]-begin)*4/(end-begin))) for p,row in nativemap.items()}
    banned={}
    order=list(nativemap)
    for i,p in enumerate(order[:-1],1):
        if phase[p]!=phase[order[i]]:
            banned.update((q,1) for q in order[max(0,i-4):i+4])
    keep={p for p in nativemap if p not in banned}
    return phase,keep


def regional_values(points,d,roi,w,h):
    edges=(roi*w/2,(roi+1)*w/2)
    out={}
    for p,row in points.items():
        prop=row['properties'][d]
        # A regionally uninterpretable positive (e.g. a temporal gap) remains unknown.
        if prop['value'] is True:
            positives=prop['boxes']
            v=any(x<edges[1] and x+ww>edges[0] and y<h and y+hh>0 for x,y,ww,hh in positives) if positives else None
        else:
            v=prop['value']
        out[int(p)]=v
    return out


def matrices(doc):
    base=point_cases(doc['native'])
    pool=doc['pools']
    legacy={d:{p:p in set(pool[d]) for p in doc['clock']} for d in DIMS}
    visible={d:{p:p in (set(pool[d])&set(pool['display'])) for p in doc['clock']} for d in DIMS}
    phase,keep=wall_scope(pool,doc['native'])
    def bi(row,d):
        if '_' not in d:
            return int(d in THEORY[row])
        a,b=(d.split('_')[i] in THEORY[row] for i in (0,2))
        return int(a and b if '_AND_' in d else a or b)
    base_roots={d:roots(doc['native'],d) for d in ATTRIBUTES}
    output={'A_nominations':{},'A_display_column':{},'B_native':{},'C_sparse':{},
            'B_time_quarters':{},'B_space_halves':{}}
    for name,pts in pool.items():
        output['A_nominations'][name]={d:count(pts,legacy[d])|{'B':bi(name,d)}
                                       for d in DIMS}
        output['A_display_column'][name]={d:count(pts,visible[d])|{'B':bi(name,d)}
                                          for d in DIMS}
        output['B_native'][name]={d:count(pts,base[d],base_roots[d])|{'B':bi(name,d)}
                                 for d in ATTRIBUTES}
        if sparse:=doc['sparse'].get(name):
            data=point_cases(sparse['points'])
            output['C_sparse'][name]={d:count(pts,data[d],roots(sparse['points'],d))|{'B':bi(name,d)}
                                      for d in ATTRIBUTES}
        output['B_time_quarters'][name]={str(k):{d:count([p for p in pts if phase[p]==k],base[d])|{'B':bi(name,d)}
                                                  for d in ATTRIBUTES} for k in range(4)}
        output['B_space_halves'][name]={str(k):{d:count(pts,regional_values(
            doc['native'],d,k,*doc['shape']))|{'B':bi(name,d)} for d in ('D1','D2','D3','D5')} for k in (0,1)}
    diag={d:output['B_native'][d][d] for d in DIMS}
    assert all(v['weight']==1 for v in diag.values() if v['n']), (doc['case'],diag)
    return output,base,phase,keep


def batches(doc,base,phase,keep):
    pts_by_quarter={q:{p for p in keep if phase[p]==q} for q in range(4)}
    return {q:{name:{d:count(sorted(set(points)&pts_by_quarter[q]),base[d]) for d in ATTRIBUTES}
                 for name,points in doc['pools'].items()} for q in range(4)}


def known_weight(cell):
    n=cell['pass']+cell['fail']
    return cell['pass']/n if n else None


def pooled(cells):
    known=sum(c['pass']+c['fail'] for c in cells)
    return sum(c['pass'] for c in cells)/known if known else None


def confirmed(cells):
    size=sum(c['n'] for c in cells)
    return sum(c['pass'] for c in cells)/size if size else None


def average(values):
    v=[x for x in values if x is not None]
    return mean(v) if v else None


def prediction(doc,fold,history):
    results=[]
    native=doc['native']
    for q in (1,3):
        local=[fold[q-1][n] for n in doc['pools']]
        trained={p for s in (0,2) for b in fold[s].values() for p in (
            b['D1']['passed_pts']+b['D1']['failed_pts']+b['D1']['unknown_pts'])}
        for name in doc['pools']:
            for d in ATTRIBUTES:
                real=fold[q][name][d]
                if not real['n']:
                    continue
                test=real['passed_pts']+real['failed_pts']+real['unknown_pts']
                assert not (set(test)&trained)
                hist=average(confirmed([other[u][name][d] for u in (0,2)]) for other in history)
                pool=[b[d] for b in local]
                estimates={'fixed':.5,'historical':hist,
                           'video':confirmed([fold[s][name][d] for s in (0,2)]),
                           'local':fold[q-1][name][d]['weight'], 'no_rank':confirmed(pool)}
                known_estimates={'video':pooled([fold[s][name][d] for s in (0,2)]),
                                 'local':known_weight(fold[q-1][name][d])}
                if d in DIMS and name==d:
                    estimates['direct_definition']=1.0
                if d in ('D1_AND_D2','D1_OR_D2'):
                    a=fold[q-1][name]['D1']['weight']
                    b=fold[q-1][name]['D2']['weight']
                    if a is not None and b is not None:
                        estimates['independence_assumption']=a*b if '_AND_' in d else a+b-a*b
                p1='D1' if '_' in d else d
                p2='D2' if '_' in d else d
                previous={tuple([native[str(p)]['scope'],r]) for p in trained for a in (p1,p2)
                          for r in native[str(p)]['properties'][a]['roots']}
                overlapping=[p for p in test if any(tuple([native[str(p)]['scope'],r]) in previous
                            for a in (p1,p2) for r in native[str(p)]['properties'][a]['roots'])]
                results.append({'q':q,'pool':name,'property':d,'actual_confirmed':real['weight'],
                                'actual_known_rate':known_weight(real),'actual_interval':real['interval'],
                                'test_n':real['n'],'test_known':real['pass']+real['fail'],
                                'test_pts':sorted(test),'root_overlap_pts':sorted(overlapping),'estimates':estimates,
                                'known_only_sensitivity':known_estimates})
    return results


def spread(a):
    if len(a)<3:
        return list(a)
    out=[a[0],a[-1]]
    jobs=[(0,len(a)-1)]
    for lo,hi in jobs:
        if hi-lo>1:
            mid=(lo+hi)//2
            out.append(a[mid])
            jobs.extend([(lo,mid),(mid,hi)])
    return out


def rotate(groups):
    return unique([g[i] for i in range(max((len(v) for v in groups),default=0)) for g in groups if i<len(g)])


def selection(doc,truth,base,phase,keep,fold):
    allowed=[p for p in doc['clock'] if p in keep and phase[p] in (1,3)]
    fallback=rotate([spread([p for p in allowed if phase[p]==q]) for q in (1,3)])
    by_carrier={d:spread(sorted(set(allowed)&set(doc['pools'][d]))) for d in doc['pools']}
    target=base['D2']
    def weighted(q,local):
        train=(q-1,) if local else (0,2)
        weights={d:confirmed([fold[i][d]['D2'] for i in train]) for d in CARRIERS}
        names=sorted(CARRIERS,key=lambda d:(weights[d] is None, -weights[d] if weights[d] is not None else 0,d))
        chosen=names[:2]
        raw=[spread([p for p in by_carrier[d] if phase[p]==q]) for d in chosen]
        return rotate(raw),{'q':q,'carriers':chosen,'estimated':weights}

    chosen={m:[] for m in ARMS}
    accepted={'S0':fallback,'S1':rotate([by_carrier[d] for d in DIMS]),'direct':spread([p for p in allowed if target[p] is True])}
    checked={'direct':allowed,'S2':by_carrier['D1'],'S3':by_carrier['D3']}
    for m,local in (('S4',False),('S5',True)):
        first,second=(weighted(q,local) for q in (1,3))
        checked[m]=rotate([first[0],second[0]])
        chosen[m]=[first[1],second[1]]
    for m in ('S2','S3','S4','S5'):
        accepted[m]=[p for p in checked[m] if target[p] is True]
    actual={}
    target_roots=roots(doc['native'],'D2')
    role_pool=set(score(doc['pools']['union'],truth)['roles'])
    special={r for r in role_pool if sum(bool(set(doc['pools'][d])&set(truth['roles'][r])) for d in DIMS)==1}
    for m in ARMS:
        picked=unique([*accepted[m],*fallback])[:min(BUDGET,len(allowed))]
        metric=score(picked,truth)
        actual[m]={'selected':picked,'selection_pure':accepted[m],'fallback_count':len(set(picked)-set(accepted[m])),
                   'natural_extra_images':0,'actual_read_count':len(picked),'cmp':count(picked,target),
                   'roles':metric['roles'],'ordered':metric['ordered'],'outside':metric['outside'],
                   'unique_baseline_roles':sorted(special&set(metric['roles'])),
                   'joint_D1_D2':count(picked,base['D1_AND_D2'])['pass'],'carrier_decisions':chosen[m],
                   'reused_predicate_roots':len({r for p in checked.get(m,[]) for r in target_roots[p]}),
                   'new_reference_kernel_calls_on_precomputed_pool':0}
    return actual


def recursive(doc,base,truth):
    original=doc['pools']['D2']
    nested={}
    for a,b in (('D1','D3'),('D3','D1')):
        initial=count(original,base[a])
        after=count(initial['passed_pts'],base[b])
        context=doc['recursive_sparse'].get(a+'_'+b,{}).get('points',{})
        sparse=count(initial['passed_pts'],point_cases(context)[b])
        nested[a+'_'+b]={'steps':[initial,after],'sparse_second':sparse,
             'native_roles':score(after['passed_pts'],truth)['roles'],'sparse_roles':score(sparse['passed_pts'],truth)['roles'],
             'lost_original_roles':sorted(set(score(original,truth)['roles'])-set(score(after['passed_pts'],truth)['roles'])),
             'roles_after_first':score(initial['passed_pts'],truth)['roles']}
    assert nested['D1_D3']['steps'][1]['passed_pts']==nested['D3_D1']['steps'][1]['passed_pts']
    return nested


def utility(doc,base,truth,phase,keep,fold):
    allowed=set(p for p in keep if phase[p] in (1,3))
    order=spread(sorted(allowed))
    samples={}
    for mode in ('compound_and','compound_or','single_D2','separate','demand_2_to_1'):
        if mode=='separate':
            chosen=rotate([[p for p in order if base[d][p] is True] for d in ('D1','D2')])[:BUDGET]
        elif mode=='demand_2_to_1':
            chosen=sorted(order,key=lambda p:-(2*(base['D2'][p] is True)+(base['D1'][p] is True)))[:BUDGET]
        else:
            attr={'compound_and':'D1_AND_D2','compound_or':'D1_OR_D2','single_D2':'D2'}[mode]
            chosen=[p for p in order if base[attr][p] is True][:BUDGET]
        samples[mode]={'selected':chosen,'roles':score(chosen,truth)['roles'],'ordered':score(chosen,truth)['ordered'],
                       'D1':count(chosen,base['D1']),'D2':count(chosen,base['D2']),
                       'AND':count(chosen,base['D1_AND_D2']),'OR':count(chosen,base['D1_OR_D2']),
                       'utility_bounds':[(2*count(chosen,base['D2'])['pass']+count(chosen,base['D1'])['pass']),
                                        (2*(count(chosen,base['D2'])['pass']+count(chosen,base['D2'])['unknown'])+
                                            count(chosen,base['D1'])['pass']+count(chosen,base['D1'])['unknown'])]}
    return samples


def load_rubrics(scratch,work):
    out={}
    for root in (scratch/'cr01',scratch/'cr02/data',scratch/'cr03/data',scratch/'cr04',scratch/'cr05/new',work/'new'):
        for file in (root/'rubric').glob('*.json'):
            out[file.stem]=file
    return out


def main(scratch,work):
    rubrics=load_rubrics(scratch,work)
    files=sorted((work/'measurements').glob('*.json.gz'))
    cached={}
    for f in files:
        doc=read(f)
        base=point_cases(doc['native'])
        phase,keep=wall_scope(doc['pools'],doc['native'])
        cached[doc['case']]=(doc['cohort'],batches(doc,base,phase,keep))
    for f in files:
        doc=read(f)
        case=doc['case']
        truth=read(rubrics[case])
        assert doc['sha256']==truth['sha256'] and doc['clock']==[p['pts'] for p in truth['frames']]
        matrices_doc,base,phase,keep=matrices(doc)
        fold=cached[case][1]
        history=[rows for key,(cohort,rows) in cached.items() if key!=case and cohort=='exposed']
        ranked=selection(doc,truth,base,phase,keep,fold)
        pred=prediction(doc,fold,history)
        data={'case':case,'cohort':doc['cohort'],'sha256':doc['sha256'],'time_base':doc['time_base'],
              'matrix':matrices_doc,'clock':doc['clock'],'range_recoveries':doc['ranges'],
              'recursive':recursive(doc,base,truth),'forecasts':pred,
              'partitions':{str(q):[p for p in doc['clock'] if p in keep and phase[p]==q] for q in range(4)},
              'matched':ranked,'predicates':utility(doc,base,truth,phase,keep,fold),
              'truth_opportunities':{'roles':list(truth['roles']),'ordered':truth['combinations'],
                                     'eligible_test_pool':score([p for p in keep if phase[p] in (1,3)],truth)},
              'historical_training_clips':len(history),'cold_wall_seconds':doc['wall_seconds'],
              'native_scope_counts':doc['windows'],'sparse_aliases':doc['sparse_identical_input_aliases'],
              'archive_comparison_checked':doc['archive_comparison_checked'],
              'measurement_recipe_sha256':doc['measurement_recipe_sha256'],'engine_sha256':doc['engine_sha256']}
        dump(work/'scored'/f'{case}.json.gz',data)
        print(case,'pure and matched scores, matrix and disjoint forecasts',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scratch',type=Path)
    cli.add_argument('work',type=Path)
    args=cli.parse_args()
    main(args.scratch.resolve(),args.work.resolve())
