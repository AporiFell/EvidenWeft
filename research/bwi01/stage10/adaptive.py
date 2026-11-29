"""Compare existing AMR nodes and fixed/geometry domains with matched original inputs."""
from collections import Counter
from fractions import Fraction
from itertools import product
from time import perf_counter
import subprocess

import cv2
import numpy as np

from dacf_research.prepare_inputs import ROOT,digest,read,write
from dacf_research.run import gz_dump
from evidenweft_phase1.source_review import timeline
from partial_modules_stage6.downstream import frames
from partial_modules_stage7.predict import build_feature_input
from partial_modules_stage8.refine import plan_node
from partial_modules_stage9 import ab,r1
from .materials import H,V9
from .xd import verify


def assessment_inputs(name):
    if name=='robot':
        spec=read(H/'inputs/new_cases.json')[name]
        src=H/'bound'/name
        rows=frames(src)
        p=[r['pts'] for r in rows]
        return spec,rows,[p[:5:2],p[-5::2]],[p[round(f*(len(p)-1))] for f in (.35,.52,.72)]
    spec=read(V9/'r1/spec.json')
    rows=frames(V9/'r1/scope_holdout')
    pts=read(V9/'r1/scope_holdout-r1-profile.json')['prototype_pts']
    return spec,rows,pts,[4400,5200,6200,6400]


def four(box):
    x,y,w,h=box
    return [[x+i*(w//2),y+j*(h//2), w//2 if i==0 else w-w//2,h//2 if j==0 else h-h//2]
            for j,i in product(range(2),repeat=2)]


def convert(box,src,dst):
    x,y,w,h=box
    left,right=map(lambda k:round(k*dst[0]/src[0]),(x,x+w))
    top,bottom=map(lambda k:round(k*dst[1]/src[1]),(y,y+h))
    return [left,top,right-left,bottom-top]


def measure(engine,q,a,b,box):
    groups={side:[engine.pair(p,q,box) for p in refs] for side,refs in (('a',a),('b',b))}
    summary={}
    for side,records in groups.items():
        plus=[r['root'] for r in records if r['state']=='comparable_consistent']
        diff=[r['root'] for r in records if r['state']=='comparable_local_difference']
        summary[side]={'states':[r['state'] for r in records],
            'support':verify(engine,plus[:2],2),'contrast':verify(engine,diff[:2],0),
            'roots':[r['root'] for r in records]}
    a,b=(summary[s] for s in ('a','b'))
    core={}
    for side,x,y in (('a',a,b),('b',b,a)):
        if x['support'] and y['contrast'] and not y['support']:
            proof=verify(engine,x['support']['roots']+y['contrast']['roots'],2)
            if proof:
                core[side]=proof
    return {'box':box,'source':engine.bank[q]['id'],'pts':engine.bank[q]['pts'],'by_side':summary,'core':core,
            'shared':bool(a['support'] and b['support']),
            'direct_geometries':sum(r['outside_context']['state']=='heldout_supported' for w in groups.values() for r in w),
            'unassessable_pairs':sum('comparable' not in r['state'] for w in groups.values() for r in w)}


def trigger(parent):
    states=[r for a in parent['by_side'].values() for r in a['states']]
    if 'unassessable_extrapolation' in states:
        return 'measured_projection_without_large_domain'
    if any('comparable_consistent' in a['states'] and 'comparable_local_difference' in a['states']
           for a in parent['by_side'].values()):
        return 'competing_direct_measures'
    return 'no_automatic_refinement'


def projection_mask(row,shape):
    ctx=row['outside_context']
    if ctx['state']!='heldout_supported':
        return None
    h,w=shape
    xy=np.array(ctx['fit_points']+ctx['held_points'],dtype=np.float32)
    m=np.array(ctx['affine'])
    errors=np.linalg.norm(xy[:,:2]@m[:,:2].T+m[:,2]-xy[:,2:],axis=1)
    pts=np.int32(np.rint(xy[errors<=ctx['p90_px']+1e-5,2:]))
    if len(pts)<3:
        return None
    hull=np.zeros(shape,dtype=np.uint8)
    cv2.fillConvexPoly(hull,cv2.convexHull(pts),1)
    return (hull>0)&(cv2.warpAffine(np.ones(shape,dtype=np.float32),m,(w,h))>.999)


def geometric_box(parent,engine,shape):
    box=parent['box']
    x,y,w,h=box
    components=[]
    for side in parent['by_side'].values():
        evaluated=[]
        for root in side['roots']:
            rendered=projection_mask(engine.by_root[root],shape)
            if rendered is not None:
                evaluated.append(rendered[y:y+h,x:x+w])
        if len(evaluated)<2:
            return None
        components.extend(evaluated[:2])
    common=np.logical_and.reduce(components)
    ys,xs=np.nonzero(common)
    if not len(xs):
        return None
    width,height=int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)
    if width<(w//2) or height<(h//2):
        return None
    return [x+int(xs.min()),y+int(ys.min()),width,height]


def prepare_host(name,spec,rows,parents,needed,prototype_pts,query_pts,out):
    out.mkdir()
    src=ROOT/spec['source']
    info,clock=timeline(src)
    fr=Fraction(info['time_base'])
    native=rows[0]['native_size']
    scaled=rows[0]['analysis_size']
    frame_range=[clock[0]['pts'],clock[-1]['pts']]
    watched=[r['pts'] for r in rows]
    nn=[]; jobs=[]
    for label in sorted(needed):
        box=convert(parents[label],scaled,native)
        q=needed[label][0]
        node=plan_node(label,frame_range,fr,'source',[],[],watched)|{'spatial_native':box}
        nn.append(node)
        jobs.append({'node':label,'native_roi':box,'pts':sorted([prototype_pts[0][0],q])})
    staged={'sha256':spec['sha256'],'width':native[0],'height':native[1],'time_base':info['time_base'],
            'clock':clock,'edges':[],'nodes':[plan_node('source',frame_range,fr,None,[n['id'] for n in nn],[],watched),*nn]}
    write(out/'plan.json',staged)
    write(out/'request.json',{'case':name,'source':str(src),'jobs':jobs,'query_pts':query_pts})
    if not jobs:
        return {},{'measurements':[],'restored':False,'unique_attachment_payloads':0,'elapsed_ms':0}
    with (out/'host.log').open('x',encoding='utf-8') as log:
        subprocess.run(['node',str(H/'adaptive_host.mjs'),str(out)],stdout=log,stderr=subprocess.STDOUT,
                       cwd=ROOT,timeout=310,check=True)
    receipt=read(out/'reply.json')
    result={}
    for r in receipt['measurements']:
        outer=r['job']['native_roi']
        nodes=r['proofs']
        x,y,w,h=outer
        assert all(x<=z['native_roi'][0] and y<=z['native_roi'][1] and
                   z['native_roi'][0]+z['native_roi'][2]<=x+w and z['native_roi'][1]+z['native_roi'][3]<=y+h for z in nodes)
        assert sum(n['native_roi'][2]*n['native_roi'][3] for n in nodes)==w*h
        result[r['job']['node']]=[(z['id'],convert(z['native_roi'],native,scaled)) for z in nodes]
    return result,receipt


def run(name):
    spec,rows,prototype_pts,query_pts=assessment_inputs(name)
    assert digest(ROOT/spec['source'])==spec['sha256']
    out=H/'adaptive'/name
    out.mkdir(parents=True)
    build=perf_counter()
    subset={*prototype_pts[0],*prototype_pts[1],*query_pts}
    bank,_=build_feature_input([r for r in rows if r['pts'] in subset],[spec['extent']],None)
    setup=perf_counter()-build
    by_pts={z['pts']:k for k,z in bank.rows.items()}
    anchors=[[by_pts[p] for p in ps] for ps in prototype_pts]
    shape=rows[0]['gray'].shape
    parents=ab.cells(shape)
    order=('A','B','C','D','E')
    results={}
    for arm in order:
        start=perf_counter()
        engine=r1.LocalComparison(bank.rows)
        boxes={}
        needed={}
        if arm in ('A','D','E'):
            for p in query_pts:
                for label,box in parents.items():
                    parent=measure(engine,by_pts[p],*anchors,box)
                    condition=trigger(parent)
                    boxes[p,label]=parent|{'proposed_refinement':condition}
                    if condition!='no_automatic_refinement':
                        needed.setdefault(label,[]).append(p)
        host_scopes={}
        transport={}
        if arm=='D':
            host_scopes,transport=prepare_host(name,spec,rows,parents,needed,prototype_pts,query_pts,out/'host')
        outputs=[]
        request_count=len(boxes)
        for p in query_pts:
            for label,box in parents.items():
                base=boxes.get((p,label))
                if arm=='A' or (arm=='D' and p not in needed.get(label,[])):
                    used=[(None,base)]
                else:
                    if arm=='B':
                        children=[(None,b) for b in four(box)]
                    elif arm=='C':
                        children=[(None,q) for child in four(box) for q in four(child)]
                    elif arm=='D':
                        children=host_scopes[label]
                    else:
                        direct=geometric_box(base,engine,shape)
                        children=[(None,direct)] if direct is not None else []
                    request_count+=len(children)
                    used=[(node,measure(engine,by_pts[p],*anchors,b)) for node,b in children]
                outputs.append({'parent':label,'parent_box':box,'target_pts':p,'parent_measurement':base,
                   'result':[{'amr_node_id':node,'measurement':slot} for node,slot in used],
                   'geometry_not_derived' : arm=='E' and not used})
        ran=perf_counter()-start
        gz_dump(out/f'{arm}-pairs.json.gz',list(engine.measures.values()))
        results[arm]={'rows':outputs,'regions_requested_including_probes':request_count,
            'pair_cell_fits':len(engine.measures),'unique_descriptor_matches':len(engine.matches),
            'common_scope_mask_rechecks':len(engine.valid_masks),'wall_s':ran,'host_wall_s':transport.get('elapsed_ms',0)/1000,
            'host_families_refined':len(transport.get('measurements',[])),
            'host_unique_pngs':transport.get('unique_attachment_payloads',0),'persisted_after_reopen':transport.get('restored'),
            'shared_feature_setup_s':setup}
        write(out/f'{arm}.json',results[arm])
        print(name,arm,request_count,len(engine.measures),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1010)
    for name in ('scope_holdout','robot'):
        run(name)
