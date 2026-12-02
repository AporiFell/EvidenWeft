"""Source-only research nominations, with independent address and phase scoring."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from media import legacy
from runner import digest,read,read_gzip,setup_history
from experiment import iter_suite,load
from audit import r0_rows
from evolution import CHANGE
from evidence import historic_catalog
from evaluate import assess


def evidence_routes(doc,measured,data):
    output=defaultdict(list)
    by_pair={tuple(r['pts']):r for r in doc['comparisons'] if 'near' in r['modes']}
    for pts,rows in r0_rows(data,doc['case'],doc['source_sha256']):
        if pts in by_pair and rows:
            output['R0'].append({'pts':list(pts),'roots':[rows[0]['root']],
                                 'states':sorted({r['state'] for r in rows}),'scope':'native point-pair movement'})
    for row in by_pair.values():
        for arm in ('R3','R4'):
            valid=[r for r in row['arms'][arm] if r['relation'] in CHANGE
                   and (arm=='R3' or r['reference'] is not None)]
            if valid:
                output[arm].append({'pts':row['pts'],'roots':[row['root']],
                                    'states':sorted({v['relation'] for v in valid}),
                                    'scope':valid[0]['scope']})
    rows=measured['evolution'].get('mixed',{})
    for chain in rows.get('chains',[])+rows.get('extended',[]):
        output['E'].append({k:chain[k] for k in ('pts','roots','states','shared_point_counts','scope')})
    return dict(output)


def score_case(root,upstream,case,profile):
    doc,video,_=load(upstream,case,profile)
    measured=read_gzip(root/'experiment'/profile/case/'measurements.json.gz')
    if digest(root/'experiment'/profile/case/'measurements.json.gz')!=read(root/'experiment'/profile/case/'done.json')['sha256']:
        raise ValueError('Proposal checkpoint changed')
    routes=evidence_routes(doc,measured,upstream/'data')
    rubric=read(upstream/'data/rubric'/f'{case}.json')
    checked=read_gzip(root/'audit'/profile/f'{case}.json.gz')
    if rubric['sha256']!=doc['source_sha256']:
        raise ValueError('Nomination truth source changed')
    legit={tuple(r['pts']) for r in checked['evolution'].get('mixed',{}).get('transitions',[])
           if r['verdict']=='verified_transition'}
    contrast={tuple(r['pts']) for r in checked['evolution'].get('mixed',{}).get('transitions',[])
              if r['C_counterfactual']}
    out={}
    for mode in ('A','C'):
        base=historic_catalog(upstream,case,mode,doc['source_sha256'],None)
        if base is None:
            continue
        pts={r['pts'] for r in base}
        same=assess(pts,rubric)
        out[mode]={'baseline':same|{'addresses':len(pts)}}
        for arm in ('R0','R3','R4','E','E_routes_only'):
            records=routes.get('E' if arm=='E_routes_only' else arm,[])
            touched={p for row in records for p in row['pts']}
            gained=touched-pts if arm!='E_routes_only' else set()
            union=pts|gained
            ref={k for row in records for k in row['roots']}
            covered=sum(set(p)<=union for p in legit)
            out[mode][arm]=assess(union,rubric)|{
                'addresses':len(union),'new_addresses':len(gained),'reachable_old_addresses':len(touched&pts),
                'measurement_roots':len(ref),'local_routes':len({tuple(r['pts']) for r in records}),
                'verified_episode_address_sequences':covered,
                'verified_counterfactual_address_sequences':sum(set(p)<=union for p in contrast)}
        out[mode]['baseline']['verified_episode_address_sequences']=sum(set(p)<=pts for p in legit)
        out[mode]['baseline']['verified_counterfactual_address_sequences']=sum(set(p)<=pts for p in contrast)
    return {'case':case,'profile':profile,'source_sha256':doc['source_sha256'],'scene':rubric['spec']['scene'],
            'baselines':out,'available_verified_sequences':len(legit)}


def query_payload(root,case,profile,output):
    from if16_research.nominate import proposal
    from if16_research.common import frame_key
    from if16_research.select import group_roots
    from if17_research.catalog import build_catalog
    from p223_runtime import graph,figure1

    doc,video,_=load(root,case,profile)
    measured=read_gzip(root/'experiment'/profile/case/'measurements.json.gz')
    chains=measured['evolution'].get('mixed',{}).get('chains',[])
    if not chains:
        raise ValueError('This case has no witnessed transition')
    chain=min(chains,key=lambda z:(z['pts'][-1]-z['pts'][0],z['pts']))
    stream,points=legacy.probe(video)
    clock={r['pts']:r for r in points}
    source={'path':str(video),'time_base':doc['time_base'],'sha256':doc['source_sha256'],
            'probe':{k:stream[k] for k in ('width','height')}}
    rows=[]
    grouped=defaultdict(list)
    meta={}
    for rank,p in enumerate(chain['pts']):
        frame={'pts':p,'source_frame':clock[p]['frame'],'t':clock[p]['seconds'],'time_base':doc['time_base']}
        key=frame_key(source,frame)
        row=frame|{'frame_id':key}
        rows.append(row)
        meta[key]={'pts':p,'source_frame':row['source_frame'],'time_base':doc['time_base'],'materialized':False}
    for rank,frame in enumerate(rows):
        ids=[r['frame_id'] for r in rows]
        reason=proposal('D3','scoped_evolution',rank,chain['roots'],'cr03_witnessed_evolution',ids,
                        strength=0,region=None,measurement={k:chain[k] for k in ('pts','states','shared_point_counts','scope')},
                        frame_id=frame['frame_id'])
        grouped[frame['pts']].append(reason)
    for row in rows:
        row['nominations']=grouped[row['pts']]
        row['independent_evidence_groups']=group_roots(row['nominations'])
    output.mkdir(parents=True,exist_ok=True)
    build_catalog(rows,source,meta,output)
    positions=np.array([p for step in chain['paths'] for g in step for path in g for p in path])
    low=np.maximum(0,np.floor(positions.min(axis=0)).astype(int)-5)
    high=np.minimum([stream['width'],stream['height']],np.ceil(positions.max(axis=0)).astype(int)+6)
    box=[*map(int,low),*map(int,high-low)]
    nodes=[{'id':str(i),'appearance':'witnessed-point-support','box':box,'roots':chain['roots'],
            'roles':['local_visual_evolution']} for i in range(2)]
    edges=[{'ends':['0','1'],'type':k,'roots':chain['roots']} for k in chain['states']]
    g=graph(nodes,edges)
    f=figure1({'candidate':rows[1]['frame_id'],'regions':nodes,
               'spatial_reference_observations':[],'view_color_grid':None},g)
    legacy.save(output/'figure-contract.json',{'figure1':f,'figure2':g,'known_pts':chain['pts'],
                                               'unknown_between_observations':True})
    request={'case':case,'source_path':str(video),'source_sha256':doc['source_sha256'],
             'pts':[chain['pts'][0],chain['pts'][-1]],'transition_pts':chain['pts'],
             'bounds_seconds':[clock[chain['pts'][0]]['seconds'],clock[chain['pts'][-1]]['seconds']],
             'time_base':doc['time_base'],'clock':points,'width':stream['width'],'height':stream['height'],
             'native_roi':box,'comparison_root':chain['roots'][0],'comparison_roots':chain['roots']}
    legacy.save(output/'request.json',request)
    return request


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('archive',type=Path)
    cli.add_argument('suite',choices=['near','scale','development','holdout'])
    cli.add_argument('--query-case')
    args=cli.parse_args()
    root=args.root.resolve()
    upstream,profile,names=iter_suite(root,args.archive.resolve(),args.suite)
    setup_history(root/'data')
    if args.query_case:
        query_payload(root,args.query_case,profile,root/'query'/args.query_case)
    else:
        rows=[score_case(root,upstream,case,profile) for case in names]
        legacy.save(root/f'nomination-{args.suite}.json',rows)
        print(args.suite,len(rows),'catalogue receipts',flush=True)
