"""Independent native-source audit and source-pair overlap analysis."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from media import legacy,prior
from runner import digest,dump_gzip,read,read_gzip
from review import NativeTruth,judge,project
from evolution import item_observations,state,CHANGE
from measure import geometry
from experiment import iter_suite,load

ARMS=('R0','R1','R3','R4','U','J')
CORRECT={'correct_target','correct_other','correct_redundant'}
USEFUL={'correct_target','correct_other'}


def grade(row,truth,cache):
    t,u=row['pts']
    groups=[]
    for points in row['supports']:
        key=t,u,tuple(tuple(a+b) for a,b in points)
        if key not in cache:
            cache[key]=truth.verify_group(t,u,points,3 if len(points)>1 else 1)
        groups.append(cache[key])
    judged=judge(truth,row['pts'],None,None,row['relation'],row['geometry'],groups,row['reference'])
    kinds=[]
    if judged['verdict'] in CORRECT:
        if row['reference'] is not None and row['state']=='reference_maintained':
            err=truth.reference_error(row['pts'],row['reference'])
            if err is not None and err<=2.:
                kinds.append('A_reference')
        if row['state'] not in CHANGE:
            kinds.append('B_state')
        if judged['verdict'] in USEFUL and row['state'] in CHANGE:
            kinds.append('C_pair_potential')
    detail=Counter(k for g in groups for k,n in g['point_states'].items() for _ in range(n))
    mixed=any(g['status']=='association_error' and len(set(
        truth.owner_at(t,p) for p,q in points)-{None})>1 for g,points in zip(groups,row['supports'],strict=True))
    if judged['verdict'] in ('association_error','unassessable'):
        if mixed:
            cause='mixed_starting_layers'
        elif detail['association_error']:
            cause='projection_or_layer_mismatch'
        elif detail['boundary_or_occlusion']:
            cause='boundary_or_occlusion'
        elif detail['weak_native_patch']:
            cause='weak_native_patch'
        else:
            cause='insufficient_or_unlabeled_support'
    else:
        cause=None
    return {k:row[k] for k in ('key','pts','root','state','positions','scope')}|{
        'delta_xy':row['geometry']['delta_xy'],'verdict':judged['verdict'],
        'layers':judged.get('layers'),'values':kinds,'cause':cause,
        'verified_groups':groups,'used_reference':row['reference'] is not None}


def r0_rows(data,case,source):
    folder=data/'predictions'/case/'R'
    checkpoint=read(folder/'done.json')
    path=folder/'relations.json'
    if checkpoint['inputs']['source_sha256']!=source or checkpoint['files'][path.name]!=digest(path):
        raise ValueError('Legacy R0 source or artifact changed')
    for item in read(path)['points']:
        result=[]
        for index,measure in enumerate(item['measurements']):
            before,after=measure['before'],measure['after']
            relation='approaching' if measure['change']=='approach' else 'separating'
            result.append({'key':index,'pts':item['pts'],'root':item['root'],'state':relation,'relation':relation,
                           'positions':[before,after],'scope':'short native point pair','reference':None,
                           'supports':[[[p,q]] for p,q in zip(before,after,strict=True)],
                           'geometry':geometry(before,after,(0,0))})
        yield tuple(item['pts']),result


def equivalent(a,b,radius):
    if a['state']!=b['state'] or a['layers']!=b['layers']:
        return False
    x,y=(np.array(row['positions']) for row in (a,b))
    difference=np.asarray(a['delta_xy'])
    other=np.asarray(b['delta_xy'])
    return any(np.linalg.norm(x-positions,axis=2).max()<=radius
               and np.linalg.norm(difference-vector)<=2.5
               for positions,vector in ((y,other),(y[:,::-1],-other)))


def open_equivalence(rows,radius):
    """Complete-link classes by endpoint, state and compatible validated support."""
    classes=[]
    for arm,row in rows:
        found=next((x for x in classes if all(equivalent(row,r,radius) for k,r in x)),None)
        if found is None:
            classes.append([(arm,row)])
        else:
            found.append((arm,row))
    return [{'arms':sorted({a for a,r in group}),'state':group[0][1]['state'],
             'layers':group[0][1]['layers'],'rows':len(group),
             'potential':any('C_pair_potential' in r['values'] for a,r in group)} for group in classes]


def path_layer(truth,points,pts,cached):
    key=(pts[0],pts[-1],tuple(points[0]),tuple(points[-1]))
    if key in cached:
        return cached[key]
    owner=truth.owner_at(pts[0],points[0])
    result=owner
    if owner is None or not truth.can_project:
        result=None
    else:
        for t,xy in zip(pts,points,strict=True):
            if truth.owner_at(t,xy)!=owner:
                result=None
                break
            map_at=truth.transforms(pts[0],t)[owner]
            if map_at is None or np.linalg.norm(project(map_at,points[0])-xy)>2.75:
                result=None
                break
    cached[key]=result
    return result


def verify_chain(chain,arm,observed,truth,clock,rank,path_cache):
    rows=[observed.get(((a,b),arm,k)) for a,b,k in zip(chain['pts'],chain['pts'][1:],chain['keys'])]
    if any(r is None or r['verdict'] not in CORRECT for r in rows):
        return 'endpoint_measurement_unverified',None
    same=rows[0]['layers']
    if same[0]==same[1]:
        return 'same_layer_reference_or_state',same
    if any(r['layers']!=same for r in rows):
        return 'layer_switch',None
    if not any(r['verdict'] in USEFUL for r in rows):
        return 'reference_or_redundant_state',same
    if 'paths' not in chain:
        return 'endpoint_only',same
    expected=[None,None]
    for (a,b),paths in zip(zip(chain['pts'],chain['pts'][1:]),chain['paths'],strict=True):
        pts=clock[rank[a]:rank[b]+1]
        for g,tracks in enumerate(paths):
            found=Counter(path_layer(truth,trail,pts,path_cache) for trail in tracks)
            if expected[g] is None:
                valid=[i for i in same if found[i]>=2]
                if len(valid)!=1:
                    return 'intermediate_native_support_failed',same
                expected[g]=valid[0]
            if found[expected[g]]<2:
                return 'intermediate_native_support_failed',same
    if sorted(expected)!=same:
        return 'intermediate_native_support_failed',same
    return 'verified_transition',same


def counterpart_supported(chain,layers,rubric,other,truth):
    """Evaluate the same visible support on the paired rendering."""
    if other is None or layers is None or len(set(layers))!=2:
        return False
    left={r['pts']:r for r in rubric['frames']}
    right={r['pts']:r for r in other['frames']}
    start=chain['pts'][0]
    initial=[path[0] for group in chain['paths'][0] for path in group[:1]]
    actual_layers=[truth.owner_at(start,p) for p in initial]
    if None in actual_layers or sorted(actual_layers)!=layers:
        return False
    local=[]
    for p,layer in zip(initial,actual_layers,strict=True):
        m=np.asarray(left[start]['affines'][layer])
        local.append(np.linalg.solve(m[:,:2],np.array(p)-m[:,2]))
    own,alternate=[],[]
    height,width=truth.shape
    for pts in chain['pts']:
        mask=prior.owner_masks(right[pts],prior.sprite_sizes(other['spec']),truth.shape)
        observed,pair=[],[]
        for layer,p in zip(actual_layers,local,strict=True):
            a,b=left[pts]['affines'][layer],right[pts]['affines'][layer]
            if a is None or b is None:
                return False
            x=project(np.asarray(b),p)
            xx,yy=map(int,np.rint(x))
            if not (0<=xx<width and 0<=yy<height and mask[yy,xx]==layer):
                return False
            observed.append(project(np.asarray(a),p))
            pair.append(x)
        own.append(observed[0]-observed[1])
        alternate.append(pair[0]-pair[1])
    return bool(np.max(np.linalg.norm(np.diff(own,axis=0)-np.diff(alternate,axis=0),axis=1))>=4.)


def audit(root,upstream,case,profile):
    cv2.setNumThreads(1)
    doc,video,source_receipt=load(upstream,case,profile)
    checkpoint=root/'experiment'/profile/case
    measured=checkpoint/'measurements.json.gz'
    marked=read(checkpoint/'done.json')
    if marked['sha256']!=digest(measured) or source_receipt!=marked['inputs']['cr02_result_sha256']:
        raise ValueError(f'Stale measurement: {case}')
    result=read_gzip(measured)
    datadir=upstream/'data'
    rubric=read(datadir/'rubric'/f'{case}.json')
    truth=NativeTruth(video,rubric)
    other=None
    if case.startswith('cr03-'):
        other_name=case.rsplit('-',1)[0]+('-control' if rubric['spec']['contrast'] else '-episode')
        other=read(datadir/'rubric'/f'{other_name}.json')
    old=dict(r0_rows(datadir,case,doc['source_sha256']))
    domains={tuple(r['pts']):r for r in result['variant']}
    clock=doc['pts']
    rank={p:i for i,p in enumerate(clock)}
    cache={}
    path_cache={}
    lookup={}
    timeline=[]
    for item in doc['comparisons']:
        ends=tuple(item['pts'])
        relations={}
        four=list(item_observations(item,'R4'))
        three=list(item_observations(item,'R3'))
        wanted={'R4':four,'R3':three}
        if 'near' in item['modes']:
            variant=domains[ends]
            wanted|={'R1':list(item_observations(item,'R1')),
                     'U':list(item_observations(variant,'U')),'J':list(item_observations(variant,'J'))}
            if ends in old:
                wanted['R0']=old[ends]
        for arm,rows in wanted.items():
            relations[arm]=[grade(r,truth,cache) for r in rows]
            for row in relations[arm]:
                lookup[ends,arm,row['key']]=row
        core=('R0','R1','R3','R4')
        eligible=all(arm in relations for arm in core)
        compact=[(k,r) for k in core for r in relations.get(k,[]) if r['verdict'] in CORRECT]
        timeline.append({'pts':item['pts'],'modes':item['modes'],'source_pair_root':item['root'],
                         'arms':{k:{'verdicts':dict(Counter(r['verdict'] for r in v)),
                                    'values':dict(Counter(c for r in v for c in r['values'])),
                                    'causes':dict(Counter(r['cause'] for r in v if r['cause']))}
                                 for k,v in relations.items()},
                         'overlap':[open_equivalence(compact,j) for j in (5,9)] if eligible else None})
    tested={}
    for mode,vals in result['evolution'].items():
        arm='R3' if mode=='R3-near' else 'R4'
        evaluated=[]
        for chain in vals['chains']+vals['extended']:
            verdict,layers=verify_chain(chain,arm,lookup,truth,clock,rank,path_cache)
            judged={k:chain[k] for k in ('pts','states','roots','keys','shared_point_counts')}
            judged|={'verdict':verdict,'layers':layers,
                     'C_counterfactual':bool(verdict=='verified_transition' and counterpart_supported(chain,layers,rubric,other,truth))}
            judged['C_two_non_environment_layers']=bool(judged['C_counterfactual'] and 0 not in layers)
            evaluated.append(judged)
        tested[mode]={k:v for k,v in vals.items() if k not in ('chains','extended')}|{'transitions':evaluated}

    baseline=[]
    by_pair={tuple(item['pts']):item for item in doc['comparisons']}
    for row in result['stage16_baseline']:
        a,b,c=row['pts']
        keys=[]
        for p,q,g,relation in zip((a,b),(b,c),row['groups'],row['states'],strict=True):
            item=by_pair[p,q]
            index=next(i for i,z in enumerate(item['arms']['R4']) if z['groups']==g and z['relation']==relation)
            keys.append(index)
        status,layers=verify_chain(row|{'keys':keys},'R4',lookup,truth,clock,rank,path_cache)
        baseline.append({'pts':row['pts'],'states':row['states'],'verdict':status,'layers':layers})
    for func in (truth.owners,truth.transforms):
        func.cache_clear()
    target=root/'audit'/profile
    target.mkdir(parents=True,exist_ok=True)
    payload={'case':case,'profile':profile,'asset_id':doc['asset_id'],'time_base':doc['time_base'],
             'scene':rubric['spec']['scene'],'paired_variant':rubric['spec'].get('contrast'),
             'domain_counts':result['domain_counts'],'comparisons':timeline,'evolution':tested,'E0':baseline}
    dump_gzip(target/f'{case}.json.gz',payload)
    return case


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('archive',type=Path)
    cli.add_argument('suite',choices=['near','scale','development','holdout'])
    cli.add_argument('--jobs',type=int,default=2)
    cli.add_argument('--select',nargs='+')
    args=cli.parse_args()
    if args.suite=='holdout':
        from protocol import verify
        verify()
    root=args.root.resolve()
    upstream,profile,names=iter_suite(root,args.archive,args.suite)
    if args.select:
        if not set(args.select)<=set(names):
            raise ValueError('Unknown selected case')
        names=args.select
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for case in pool.map(audit,[root]*len(names),[upstream]*len(names),names,[profile]*len(names)):
            print(case,'audited',flush=True)
