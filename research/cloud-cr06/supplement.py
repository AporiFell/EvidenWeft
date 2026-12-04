"""Exploratory full-duration coverage and an additional reordered genuinely distinct pair.

The primary held-out protocol and its scoring stay frozen. Every full-duration
weighted decision uses the complementary quarter parity for that decision.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2
from PIL import Image

from analysis import (ARMS, BUDGET, batches, confirmed, load_rubrics, point_cases, rotate, spread, wall_scope)
from reference import (CARRIERS, DIMS, by_window, dump, perform, published, read, source_frames)
from replay import score, unique

ORDERS=(
    'cr04-d-repeated','cr04-d-micro','cr04-d-parallax','cr04-d-boundary','cr04-d-screen','cr04-d-flash',
)


def coverage(doc,truth,video):
    base=point_cases(doc['native'])
    phase,keep=wall_scope(doc['pools'],doc['native'])
    fold=batches(doc,base,phase,keep)
    context={d:sorted(keep&set(v)) for d,v in doc['pools'].items()}
    time=spread(sorted(keep))
    target={p for p,v in base['D2'].items() if v is True}
    default={'S0':time,'S1':rotate([spread(context[d]) for d in DIMS]),
             'S2':spread(sorted(set(context['D1'])&target)),
             'S3':spread(sorted(set(context['D3'])&target)),
             'direct':spread(sorted(keep&target))}
    plans={}
    for mode in ('S4','S5'):
        choices=[]
        for q in range(4):
            selected=(q^1,) if mode=='S5' else tuple(i for i in range(4) if i%2!=q%2)
            weights={d:confirmed([fold[i][d]['D2'] for i in selected]) for d in CARRIERS}
            order=sorted(weights,key=lambda d:(weights[d] is None,-(weights[d] or 0),d))[:2]
            pts=[p for p in rotate([spread([p for p in context[d] if phase[p]==q]) for d in order]) if p in target]
            choices.append({'test_q':q,'training_q':selected,'ranked_carriers':order,'estimates':weights,'pts':pts})
        default[mode]=rotate([item['pts'] for item in choices])
        plans[mode]=choices
    selections={m:unique([*default[m],*time])[:BUDGET] for m in ARMS}
    actual=sorted({p for points in selections.values() for p in points})
    src,_=source_frames(video,lambda _: {})
    frames={r['pts']:r for r in src}
    native={}
    for p in actual:
        f=frames[p]
        assert f['rgb_sha256']==doc['native'][str(p)]['rgb_sha256']
        buffer=BytesIO()
        Image.fromarray(cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB)).save(buffer,format='PNG')
        native[p]={'source_frame':f['source_frame'],'png_sha256':sha256(buffer.getvalue()).hexdigest(),
                   'rgb_sha256':f['rgb_sha256']}
    return {'case':doc['case'],'sha256':doc['sha256'],'time_base':doc['time_base'],'cohort':doc['cohort'],
            'eligible':score(time,truth),'choices':plans,'native_pngs':native,
            'arms':{m:{'pts':pts,'score':score(pts,truth),'F_D2_positive':sum(p in target for p in pts)}
                    for m,pts in selections.items()}}


def orders_probe(runtime,doc,rubric,source_video):
    engine,_,_,params,quality=runtime
    frames,stream=source_frames(source_video,quality)
    metadata={'sha256':doc['sha256'],'time_base':stream['time_base'],'path':str(source_video)}
    by_pts={f['pts']:f for f in frames}
    values=point_cases(doc['native'])
    result={}
    for first,second in (('D2','D3'),('D3','D2')):
        population=doc['pools']['T']
        keep=[p for p in population if values[first][p] is True]
        measured={}
        scopes=[]
        for rows in by_window([by_pts[p] for p in keep]).values():
            result_set,_,scope=perform(engine,metadata,rows,params.max_gap_s)
            measured.update(result_set)
            scopes.append(scope)
        second_values={p:v['properties'][second]['value'] for p,v in measured.items()}
        emitted=[p for p in keep if second_values[p] is True]
        result[first+'_'+second]={'first':first,'second':second,'starting_pts':population,'first_pass':keep,
                'native_composite':[p for p in keep if values[second][p] is True],
                'sparse_composite':emitted,'unknown_sparse':[p for p in keep if second_values[p] is None],
                'second_measurement':measured,'scopes':scopes,'roles':score(emitted,rubric)}
    assert result['D2_D3']['native_composite']==result['D3_D2']['native_composite']
    return {'case':doc['case'],'sha256':doc['sha256'],'time_base':doc['time_base'],'orderings':result}


def main(scratch,work):
    roots=load_rubrics(scratch,work)
    runtime=published(scratch/'cr04')
    full=[]
    orders=[]
    for f in sorted((work/'measurements').glob('*.json.gz')):
        doc=read(f)
        path=roots[doc['case']]
        rubric=read(path)
        video=path.parents[1]/'media'/doc['case']/'source.mp4'
        full.append(coverage(doc,rubric,video))
        if doc['case'] in ORDERS:
            orders.append(orders_probe(runtime,doc,rubric,video))
    dump(work/'full-duration-exploratory.json.gz',full)
    dump(work/'recursive-order-exploratory.json.gz',orders)
    aggregate={}
    for split in ('exposed','holdout'):
        rows=[x for x in full if x['cohort']==split]
        aggregate[split]={'cases':len(rows),'eligible_groups':sum(len(x['eligible']['ordered']) for x in rows),
              'roles':sum(len(x['eligible']['roles']) for x in rows),
              'total':{m:[sum(len(x['arms'][m]['pts']) for x in rows),
                          sum(len(x['arms'][m]['score']['roles']) for x in rows),
                          sum(len(x['arms'][m]['score']['ordered']) for x in rows)] for m in ARMS}}
    dump(work/'supplement-summary.json',{'full_duration':aggregate,
                'recursive_case_total':len(orders),'sparse_order_diff_clips':sum(
                    a['orderings']['D2_D3']['sparse_composite']!=a['orderings']['D3_D2']['sparse_composite'] for a in orders)})
    print(len(full),'exploratory original-read plans and',len(orders),'exploratory distinct-predicate orderings')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scratch',type=Path)
    cli.add_argument('work',type=Path)
    a=cli.parse_args()
    main(a.scratch.resolve(),a.work.resolve())
