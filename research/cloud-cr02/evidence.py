"""Consume CR-02 measurements through existing D3, M7 and Figure 1/2 contracts."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from fixtures import legacy
from runner import read, digest, read_gzip, setup_history
from evaluate import assess

PUBLISHABLE = {'approaching','separating','direction_changed','relative_position_maintained_off_reference',
               'relative_position_maintained_while_neighbor_changes'}


def pair_support(item,rel):
    return [item['groups']['coherent'][n] for n in rel['groups']]


def reuse_points(a,b):
    distance=np.linalg.norm(np.array(a)[:,None]-np.array(b)[None,:],axis=2)
    candidates=sorted((distance[i,j],i,j) for i,j in np.argwhere(distance<=2.5))
    left,right=set(),set()
    for _,i,j in candidates:
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
    return len(left)


def shared_endpoint(item,next_item,rel,other):
    us=pair_support(item,rel)
    vs=pair_support(next_item,other)
    first=[[item['points'][str(k)][1] for k in g['points']] for g in us]
    for ordered in (vs,vs[::-1]):
        second=[[next_item['points'][str(k)][0] for k in g['points']] for g in ordered]
        counts=[reuse_points(a,b) for a,b in zip(first,second,strict=True)]
        if min(counts)>=2:
            return counts
    return None


def transitions(items):
    """Chain only observations with a shared exact source endpoint and point support."""
    by_begin=defaultdict(list)
    for row in items:
        if row['arms']['R4']:
            by_begin[row['pts'][0]].append(row)
    linked=[]
    for item in items:
        for nxt in by_begin[item['pts'][1]]:
            previous=[r for r in item['arms']['R4'] if r['local_reference'] or r['reference']]
            later=[r for r in nxt['arms']['R4'] if r['local_reference'] or r['reference']]
            for rel in previous:
                for other in later:
                    if rel['relation']==other['relation']:
                        continue
                    # Do not use general relations on a changing common field as identity continuity.
                    if all(r['relation'].endswith('_on_reference') for r in (rel,other)):
                        continue
                    evidence=shared_endpoint(item,nxt,rel,other)
                    if evidence is None:
                        continue
                    linked.append({'pts':[item['pts'][0],item['pts'][1],nxt['pts'][1]],
                                   'states':[rel['relation'],other['relation']],
                                   'groups':[rel['groups'],other['groups']],
                                   'shared_endpoint_matched_points':evidence,
                                   'comparison_roots':[item['root'],nxt['root']],
                                   'continuous_inside_intervals':'unknown'})
                    break
    return linked


def support_extent(group,item,side):
    points=np.asarray([item['points'][str(p)][side] for p in group['points']])
    a=np.floor(np.min(points,axis=0)).astype(int)
    b=np.ceil(np.max(points,axis=0)).astype(int)+1
    return [*map(int,a),*map(int,b-a)]


def current_proofs(doc,mode='near'):
    for item in doc['comparisons']:
        if mode not in item['modes']:
            continue
        for rel in item['arms']['R4']:
            if rel['relation'] not in PUBLISHABLE or rel['reference'] is None:
                continue
            yield item,rel


def build_reasons(doc, base, window, enabled=True):
    from if16_research.nominate import proposal
    positions={pts:i for i,pts in enumerate(doc['pts'])}
    scores=defaultdict(list)
    for frame in base:
        scores[frame['pts']].extend(frame['nominations'])
    if not enabled:
        return dict(scores)
    used=set()
    for item,rel in current_proofs(doc,window):
        for endpoint,pts in enumerate(item['pts']):
            record=(pts,item['root'])
            if record in used:
                continue
            used.add(record)
            bounds=[support_extent(g,item,endpoint) for g in pair_support(item,rel)]
            reasons=proposal('D3','scoped_relation_'+rel['relation'],positions[pts],[item['root']],
                 'cr02_sampled_relation',item['source_frame_ids'],
                 strength=rel['geometry']['relative_change_px'],region=None,
                 measurement={'kind':'two_image_supports','pts':item['pts'],'time_base':doc['time_base'],
                              'native_support_extents':bounds,'groups':rel['groups'],'scope':rel['scope'],
                              'raw_and_relative_vectors':rel['geometry'],'reference':rel['reference'],
                              'source_geometry_query':item['root'],'physical_relation':None},
                 frame_id=item['source_frame_ids'][endpoint])
            scores[pts].append(reasons)
    return dict(scores)


def contracts(doc, example):
    """Use the installed Figure 2 aggregation for actual supported edges."""
    from p223_runtime import graph, figure1
    item, _ = example
    groups={g['id']:g for g in item['groups']['coherent']}
    rels=[r for r in item['arms']['R4'] if r['reference'] is not None and r['relation'] in PUBLISHABLE]
    active={k for r in rels for k in r['groups']}
    nodes=[{'id':str(k),'appearance':'local-point-support','box':support_extent(groups[k],item,1),
            'roots':[item['root']],'roles':['short_interval_geometry']} for k in sorted(active)]
    edges=[{'ends':list(map(str,r['groups'])),'type':r['relation'],'roots':[item['root']]} for r in rels]
    component=graph(nodes,edges)
    # Figure 1 consumes Figure 2's shared projected-relation signature, using the
    # documented lower-level projection with explicit cross-frame evidence.
    primary=figure1({'candidate':item['source_frame_ids'][1],'regions':nodes,
                     'spatial_reference_observations':[],'view_color_grid':None},component)
    return {'figure1':primary,'figure2':component,'source_frame_ids':item['source_frame_ids'],
            'evidence_root':item['root'],'all_local_roles_unknown_physical_identity':True}


def historic_catalog(root,case,mode,source,from_cr01):
    for data in (root/'data',from_cr01):
        if data is None:
            continue
        d=data/'predictions'/case/mode
        done=d/'done.json'
        filename=d/'catalog.json'
        if done.is_file() and filename.is_file():
            identity=read(done)
            if identity['files'][filename.name]!=digest(filename) or identity['inputs']['source_sha256']!=source:
                raise ValueError(f'Baseline catalog hash changed {case} {mode}')
            return read(filename)['frames']
    return None


def validate_contracts(root,case,doc,base,reasons):
    from if16_research.select import group_roots
    from if17_research.catalog import build_catalog
    from if16_research.common import frame_key
    video=root/'data/media'/case/'source.mp4'
    source={'sha256':doc['source_sha256'],'path':str(video),'time_base':doc['time_base'],
            'probe':dict(zip(('width','height'),doc['native_size']))}
    rows,out=[],root/'catalogue'/case
    out.mkdir(parents=True,exist_ok=True)
    pool={row['pts']:row for row in legacy.probe(video)[1]}
    native={}
    for pts in sorted(reasons):
        f={'source_frame':pool[pts]['frame'],'pts':pts,'t':pool[pts]['seconds'],'time_base':doc['time_base']}
        k=frame_key(source,f)
        notes=reasons[pts]
        assert all(r['frame_id']==k for r in notes)
        rows.append(f|{'frame_id':k,'nominations':notes,'independent_evidence_groups':group_roots(notes)})
        native[k]={'pts':pts,'source_frame':f['source_frame'],'time_base':doc['time_base'],'materialized':False}
    build_catalog(rows,source,native,out)
    old={r['pts']:r['nominations'] for r in base}
    new={r['pts']:r['nominations'] for r in rows}
    assert all(new[p][:len(entries)]==entries for p,entries in old.items())
    index=read(out/'index.json')
    relation_keys=index['filters']['relationship']
    assert all(any(r['role'] in relation_keys for r in entries) for pts,entries in new.items()
               if pts not in old)
    return {'old_nomination_count':sum(map(len,old.values())),
            'old_reasons_preserved':True,'relation_queries':{k:len(v) for k,v in relation_keys.items()
                                                            if k.startswith('scoped_relation_')},
            'catalog_source_sha':index['source_sha256'],'original_requests_made':0}


def run(root,case,profile,old):
    path=root/'runs'/profile/case/'comparison.json.gz'
    doc=read_gzip(path)
    if digest(path)!=read(path.parent/'done.json')['sha256']:
        raise ValueError('Prediction receipt changed')
    sha=doc['source_sha256']
    rubric=read(root/'data/rubric'/f'{case}.json')
    if rubric['sha256']!=sha:
        raise ValueError('Rubric source mismatch')
    out={'case':case,'asset_id':doc['asset_id'],'time_base':doc['time_base'],'natural_catalog':{},
         'linked_changes':transitions([x for x in doc['comparisons'] if 'near' in x['modes']])}
    for arm in ('A','C'):
        base=historic_catalog(root,case,arm,sha,old)
        if base is None:
            continue
        off=build_reasons(doc,base,'near',False)
        baseline={r['pts'] for r in base}
        assert {r['pts']:r['nominations'] for r in base}==off
        augmented=build_reasons(doc,base,'near')
        new=set(augmented)-baseline
        total={r['evidence_root_ids'][0] for rows in augmented.values() for r in rows
               if r['evidence_family']=='cr02_sampled_relation'}
        out['natural_catalog'][arm]={'baseline':assess(baseline,rubric),'augmented':assess(set(augmented),rubric),
                                     'baseline_count':len(baseline),'augmented_count':len(augmented),
                                     'new_addresses':sorted(new),'unique_relation_roots':len(total),
                                     'exact_old_reasons_preserved':True}
        if arm=='A' and case in ('cr02-local-pan-0','cr02-together-0','approach-00','cr02-relay-0','cr02-hinge-0'):
            out['projection_contract']=validate_contracts(root,case,doc,base,augmented)
            sample=next(current_proofs(doc),None)
            if sample:
                out['figure_contract']=contracts(doc,sample)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--suite',required=True)
    parser.add_argument('--profile',required=True)
    parser.add_argument('--reuse-cr01',type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    setup_history(root/'data')
    records=[run(root,case,args.profile,args.reuse_cr01) for case in read(root/'data'/f'{args.suite}.json')]
    legacy.save(root/f'evidence-{args.suite}-{args.profile}.json',records)
    print(args.suite,len(records),'nomination and state records',flush=True)
