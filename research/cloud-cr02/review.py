"""Open relation assessments after native decode and independent rubric lookup."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from fixtures import legacy, owner_masks, sprite_sizes, hom
from measure import geometry
from runner import read, digest, read_gzip, dump_gzip
from relation import decode
from evaluate import expected_point, matched_endpoints

GROUP_NAMES = {'R1':'spatial','R2':'spatial','R3':'coherent','R4':'coherent'}
CHANGE = {'approaching','separating','direction_changed'}


def project(m,xy):
    return np.asarray(xy)@m[:,:2].T+m[:,2]


def difference(a,b):
    return (hom(np.asarray(b)) @ np.linalg.inv(hom(np.asarray(a))))[:2]


class NativeTruth:
    def __init__(self, video, rubric):
        stream, rows=legacy.probe(video)
        if digest(video)!=rubric['sha256']:
            raise ValueError('Source drift across prediction and rubric')
        self.pts={r['pts']:r['frame'] for r in rows}
        self.frames={r['pts']:r for r in rubric['frames']}
        self.rasters=decode(video,stream,rows)
        self.grays=[cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) for frame in self.rasters]
        self.shape=self.grays[0].shape
        self.spec=rubric['spec']
        self.layered='affines' in rubric['frames'][0]
        self.old_relations=rubric['frames'][0].get('actor_xywh_before_affine') is not None
        self.old_first=rubric['frames'][0]
        self.can_project=self.layered or self.old_relations

    @lru_cache(maxsize=64)
    def owners(self,pts):
        row=self.frames[pts]
        if self.layered:
            return owner_masks(row,sprite_sizes(self.spec),self.shape)
        owner=np.zeros(self.shape,np.uint8)
        if not self.old_relations:
            return owner
        for k,key in enumerate(('target_xywh_before_affine','actor_xywh_before_affine'),1):
            box=row[key]
            if box is not None:
                x,y,w,h=box
                owner[max(0,y):y+h,max(0,x):x+w]=k
        if row['affine'] is not None:
            owner=cv2.warpAffine(owner,np.asarray(row['affine']),self.shape[::-1],
                                 flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT)
        return owner

    def affines(self,pts):
        row=self.frames[pts]
        if self.layered:
            return row['affines']
        bg=np.eye(2,3)
        if self.spec['scene'] in ('camera','parallax'):
            bg[:,2]=np.subtract(row['target_xywh_before_affine'][:2],self.old_first['target_xywh_before_affine'][:2])
        camera=hom(np.asarray(row['affine'] if row['affine'] is not None else np.eye(2,3)))
        matrices=[(camera@hom(bg))[:2]]
        for key in ('target_xywh_before_affine','actor_xywh_before_affine'):
            box=row[key]
            if box is None:
                matrices.append(None)
            else:
                x,y=box[:2]
                matrices.append((camera@hom(np.array([[1.,0.,x],[0.,1.,y]])))[:2])
        return matrices

    @lru_cache(maxsize=2048)
    def transforms(self,a,b):
        return [difference(x,y) if x is not None and y is not None else None
                for x,y in zip(self.affines(a),self.affines(b),strict=True)]

    def owner_at(self,t,p):
        x,y=(int(round(v)) for v in p)
        h,w=self.shape
        if not (3<=x<w-3 and 3<=y<h-3):
            return None
        block=self.owners(t)[y-3:y+4,x-3:x+4]
        k=int(block[3,3])
        return k if np.all(block==k) else None

    def pixel_check(self,t,u,p,q):
        a,b=(self.grays[self.pts[k]] for k in (t,u))
        x=cv2.getRectSubPix(a,(7,7),tuple(p)).astype(np.float32)
        y=cv2.getRectSubPix(b,(7,7),tuple(q)).astype(np.float32)
        x-=x.mean()
        y-=y.mean()
        if min(x.std(),y.std())<4.:
            return None
        return float(np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y)))

    def verify_point(self,t,u,p,q):
        first,second=self.owner_at(t,p),self.owner_at(u,q)
        if first is None or second is None:
            return 'boundary_or_occlusion',None,None
        if not self.can_project:
            return 'scope_without_layer_annotation',None,None
        mapping=self.transforms(t,u)[first]
        if mapping is None:
            return 'boundary_or_occlusion',None,None
        expected=project(mapping,p)
        if self.owner_at(u,expected)!=first:
            return 'boundary_or_occlusion',None,None
        if first!=second or np.linalg.norm(expected-q)>2.25:
            return 'association_error',None,None
        correlation=self.pixel_check(t,u,p,q)
        if correlation is None or correlation<.60:
            return 'weak_native_patch',None,None
        return 'supported',first,expected.tolist()

    def verify_group(self,t,u,points,min_count):
        matches=[]
        counts=Counter()
        for p,q in points:
            state,layer,expected=self.verify_point(t,u,p,q)
            counts[state]+=1
            if state=='supported':
                matches.append((layer,p,expected))
        domains=Counter(k for k,_,_ in matches)
        if domains:
            layer,frequency=domains.most_common(1)[0]
            if frequency>=min_count and frequency>=.75*len(points):
                relevant=[(a,b) for k,a,b in matches if k==layer]
                before,after=np.median(np.asarray(relevant),axis=0)
                return {'status':'supported','layer':layer,'before':before.tolist(),'after':after.tolist(),
                        'validated':frequency,'tested':len(points),'point_states':dict(counts)}
            if len(domains)>1 and sum(domains.values())>=min_count:
                return {'status':'association_error','tested':len(points),'point_states':dict(counts)}
        return {'status':'association_error' if counts['association_error']>=min_count else 'unassessable',
                'tested':len(points),'point_states':dict(counts)}

    def target_possible(self, pts):
        t,u=pts
        if self.layered:
            r,s=(self.frames[k] for k in pts)
            if any(f['visible_areas'][i]<300 for f in (r,s) for i in (1,2)):
                return False
            centers=[np.asarray(x['affines'][1])[:,2]-np.asarray(x['affines'][2])[:,2] for x in (r,s)]
            return bool(abs(np.linalg.norm(centers[1])-np.linalg.norm(centers[0]))>=4)
        return expected_point(self.frames,t,u) in ('approach','separation')

    def strict_old(self,pts,g,h):
        if self.layered:
            return False
        if not self.target_possible(pts):
            return False
        for u,v in ((g,h),(h,g)):
            mock={'before':[u['before'],v['before']],'after':[u['after'],v['after']]}
            if matched_endpoints(mock,self.frames,pts):
                return True
        return False

    def reference_error(self,pts,reference):
        if reference is None or not self.can_project:
            return None
        a,b=pts
        actual=self.transforms(a,b)[0]
        region=np.array(reference['before_hull'])
        expected=project(actual, region)
        predicted=project(np.array(reference['matrix']),region)
        return float(np.median(np.linalg.norm(predicted-expected,axis=1)))


def judge(truth,pts,u,v,relation,geometry_row,verification,reference):
    if any(g['status']=='association_error' for g in verification):
        return {'verdict':'association_error'}
    if any(g['status']!='supported' for g in verification):
        return {'verdict':'unassessable'}
    layers=sorted(g['layer'] for g in verification)
    original=geometry([g['before'] for g in verification],[g['after'] for g in verification],(0,0),reference)
    error=float(np.linalg.norm(np.asarray(geometry_row['delta_xy'])-original['delta_xy']))
    detail={'layers':layers,'relative_error_px':error,'supported_points':[g['validated'] for g in verification],
            'expected_geometry':{k:original[k] for k in ('delta_xy','distance_delta_px','angle_delta_deg')}}
    radial=original['distance_delta_px']
    d=original['relative_change_px']
    wrong_angle = relation=='direction_changed' and (
        d<1.2 or abs(radial)>.7*d or abs(original['angle_delta_deg'])<.6
        or original['angle_delta_deg']*geometry_row['angle_delta_deg']<0
    )
    if (error>2.35 or relation=='separating' and radial<=.7 or relation=='approaching' and radial>=-.7
        or wrong_angle or relation.startswith('relative_position_maintained') and d>2.2):
        return detail|{'verdict':'geometry_error'}
    corrected=geometry([g['before'] for g in verification],[g['after'] for g in verification],(0,0),
                       {'matrix':truth.transforms(*pts)[0].tolist()})
    genuine_change=corrected['relative_change_px']>2.
    same_ref=relation.endswith('_on_reference')
    if layers==[1,2] and (genuine_change or relation.startswith('relative_position_maintained') and not same_ref):
        return detail|{'verdict':'correct_target'}
    if layers[0]!=layers[1] and not same_ref and (genuine_change or layers[0]!=0):
        return detail|{'verdict':'correct_other'}
    return detail|{'verdict':'correct_redundant'}


def review_comparisons(doc,truth,rubric):
    rows=[]
    for item in doc['comparisons']:
        t,u=item['pts']
        verified={}
        out={'pts':item['pts'],'frame_indices':item['frame_indices'],'modes':item['modes'],'span_seconds':item['span_seconds'],
             'scope_root':item['root'],'expected_target_changed':truth.target_possible(item['pts']),
             'correspondence':item['correspondence'],'state':item['state'],'relations':{},
             'group_counts':{k:len(v) for k,v in item['groups'].items()},'reference_state':item['reference']['status'],
             'R2_equivalence_px':item['R2']['maximum_relative_delta_difference_px']}
        for arm, relations in item['arms'].items():
            style=GROUP_NAMES[arm]
            groups=item['groups'][style]
            assessed=[]
            for relation in relations:
                left,right=(groups[i] for i in relation['groups'])
                proofs=[]
                for g in (left,right):
                    key=(style,g['id'])
                    if key not in verified:
                        tracks=[item['points'][str(n)][:2] for n in g['points']]
                        verified[key]=truth.verify_group(t,u,tracks,3)
                    proofs.append(verified[key])
                ref=relation['local_reference'] or (item['reference'].get('chosen') if relation['reference'] else None)
                result=judge(truth,item['pts'],left,right,relation['relation'],relation['geometry'],proofs,ref)
                strict=False
                if relation['relation'] in ('approaching','separating') and truth.strict_old(item['pts'],left,right):
                    predicted='approach' if relation['relation']=='approaching' else 'separation'
                    strict=predicted==expected_point(truth.frames,t,u)
                assessed.append({'groups':relation['groups'],'relation':relation['relation'],'reference':relation['reference'],
                                 'strict_cr01_target':strict,'geometry':{
                                     k:relation['geometry'][k] for k in ('positions','delta_xy','distance_delta_px','angle_delta_deg')},
                                 'group_proofs':proofs} | result)
            out['relations'][arm]=assessed
        out['relations']['R2']=out['relations']['R1']
        chosen=item['reference'].get('chosen')
        if chosen:
            out['chosen_reference']={'name':chosen['name'],'heldout':chosen['inlier_fraction'],
                                     'median_geometry_error_px':truth.reference_error(item['pts'],chosen)}
        phase=item['reference'].get('phase_translation')
        if phase and phase['registration_valid'] and truth.can_project:
            m=truth.transforms(t,u)[0]
            x=np.array([[50.,50.],[160.,90.],[250.,130.]])
            out['legacy_phase_error_px']=float(np.median(np.linalg.norm(
                project(m,x)-x-[phase['dx'],phase['dy']],axis=1)))
        rows.append(out)
    return rows


def old_relations(data,case,truth,sha):
    source=data/'predictions'/case
    results={}
    for arm,tag in [('R0','R'),('M0','M')]:
        folder=source/tag
        if not (folder/'done.json').is_file():
            continue
        status=read(folder/'done.json')
        datafile=folder/'relations.json'
        if status['inputs']['source_sha256']!=sha or status['files'][datafile.name]!=digest(datafile):
            raise ValueError(f'Legacy receipt changed for {case} {arm}')
        record=read(datafile)
        if tag=='M':
            kinds=Counter(r['measurement']['kind'] for r in record['structured'])
            coverage=sorted({r['measurement']['target_pts'] for r in record['structured'] if r['dimension_id']=='D3'})
            results[arm]={'kind_counts':dict(kinds),'D3_pts':coverage,
                          'trace_states':dict(Counter(r['state'] for r in record['trace'])),
                          'scope':'local projected support, no two-structure correspondence claim'}
            continue
        reviewed=[]
        for pair in record['points']:
            t,u=pair['pts']
            assessed=[]
            for measure in pair['measurements']:
                tracks=list(zip(measure['before'],measure['after'],strict=True))
                checks=[truth.verify_group(t,u,[p],1) for p in tracks]
                out=geometry(measure['before'],measure['after'],(0,0))
                key='approaching' if measure['change']=='approach' else 'separating'
                row=judge(truth,pair['pts'],None,None,key,out,checks,None)
                strict=not truth.layered and truth.target_possible(pair['pts']) and (
                    measure['change']==expected_point(truth.frames,t,u)
                    and matched_endpoints(measure,truth.frames,pair['pts']))
                assessed.append({'strict_cr01_target':strict,'before':measure['before'],'after':measure['after'],
                                 'relation':key}|row)
            reviewed.append({'pts':pair['pts'],'expected_target_changed':truth.target_possible(pair['pts']),
                             'relations':assessed,'state':pair['state']})
        results[arm]=reviewed
    return results


def summary(rows, legacy_rows):
    totals={}
    for mode in ('5fps','10fps','adjacent','near','long','multi'):
        selected=[r for r in rows if mode=='multi' or mode in r['modes']]
        if not selected:
            continue
        entry={}
        for arm in ('R1','R2','R3','R4'):
            values=[(r,p) for r in selected for p in r['relations'][arm]]
            verdict=Counter(p['verdict'] for r,p in values)
            good={'correct_other','correct_target'}
            entry[arm]={'comparisons':len(selected),'outputs':len(values),
                        'output_comparisons':sum(bool(r['relations'][arm]) for r in selected),
                        'actual_target_eligible':sum(r['expected_target_changed'] for r in selected),
                        'strict_old_target_pairs':sum(any(p['strict_cr01_target'] for p in r['relations'][arm]) for r in selected),
                        'scoped_nonredundant_pairs':len({tuple(r['pts']) for r,p in values if p['verdict'] in good}),
                        'verdict':dict(verdict),
                        'reference_status':dict(Counter(r['reference_state'] for r in selected)),
                        'preservation':dict(Counter(p['verdict'] for r,p in values if p['relation'].startswith('relative_position_maintained'))),
                        'relation_kinds':dict(Counter(p['relation'] for r,p in values)),
                        'distinct_output_pts':len({t for r,p in values for t in r['pts']}),
                        'span_min_max':[min(r['span_seconds'] for r in selected),max(r['span_seconds'] for r in selected)]}
        totals[mode]=entry
    if 'R0' in legacy_rows:
        history=legacy_rows['R0']
        values=[p for r in history for p in r['relations']]
        totals['R0']={'comparisons':len(history),'outputs':len(values),
                     'actual_target_eligible':sum(r['expected_target_changed'] for r in history),
                     'strict_old_target_pairs':sum(any(p['strict_cr01_target'] for p in r['relations']) for r in history),
                     'verdict':dict(Counter(p['verdict'] for p in values))}
    if 'M0' in legacy_rows:
        totals['M0']=legacy_rows['M0']
    return totals


def worker(root,case,profile):
    folder=root/'runs'/profile/case
    doc=read_gzip(folder/'comparison.json.gz')
    if digest(folder/'comparison.json.gz')!=read(folder/'done.json')['sha256']:
        raise ValueError('Prediction receipt mismatch')
    data=root/'data'
    rubric=read(data/'rubric'/f'{case}.json')
    video=data/'media'/case/'source.mp4'
    truth=NativeTruth(video,rubric)
    rows=review_comparisons(doc,truth,rubric)
    legacy_rows=old_relations(data,case,truth,doc['source_sha256'])
    # Clear method caches, whose keys include the per-video instance.
    for f in (truth.owners,truth.transforms):
        f.cache_clear()
    result={'case':case,'asset_id':doc['asset_id'],'time_base':doc['time_base'],'suite_label':truth.spec['partition'],
            'comparisons':rows,'legacy':legacy_rows,'summary':summary(rows,legacy_rows)}
    output=root/'review'/profile
    output.mkdir(parents=True,exist_ok=True)
    dump_gzip(output/f'{case}.json.gz',result)


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--suite',default='inherited-smoke')
    parser.add_argument('--profile',default='near')
    parser.add_argument('--jobs',type=int,default=2)
    args=parser.parse_args()
    if args.suite=='new-holdout':
        from freeze import verify
        verify()
    cv2.setNumThreads(1)
    root=args.root.resolve()
    names=read(root/'data'/f'{args.suite}.json')
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for name,_ in zip(names,pool.map(worker,[root]*len(names),names,[args.profile]*len(names)),strict=True):
            print(name,'reviewed',flush=True)
