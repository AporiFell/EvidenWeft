"""Research extension of M1/M3. Supports belong to a comparison, not an identity."""
from collections import defaultdict

import cv2
import numpy as np


def descriptor_frame(gray):
    sift = cv2.SIFT_create(nfeatures=420)
    keys, desc = sift.detectAndCompute(gray,None)
    pts = np.asarray([k.pt for k in keys],np.float32).reshape(-1,2)
    return pts,desc


def source_tracks(grays, i, j, cache, mutual, elapsed):
    a,b = grays[i],grays[j]
    if ('gftt',i) not in cache:
        cache['gftt',i] = cv2.goodFeaturesToTrack(a, 300,.012,4)
    corners = cache['gftt',i]
    start,end,err = np.empty((0,2)),np.empty((0,2)),np.empty(0)
    flow_count = 0
    if corners is not None and len(corners)>=3:
        moved, ok, score = cv2.calcOpticalFlowPyrLK(a,b,corners,None,winSize=(15,15),maxLevel=2)
        rev, back, _ = cv2.calcOpticalFlowPyrLK(b,a,moved,None,winSize=(15,15),maxLevel=2)
        error = np.linalg.norm(rev[:,0]-corners[:,0],axis=1)
        height,width = a.shape
        valid = (ok[:,0]==1)&(back[:,0]==1)&(error<.70)&(score[:,0]<27)&np.isfinite(moved[:,0]).all(axis=1)
        valid &= np.all((moved[:,0]>=2)&(moved[:,0]<np.array([width-2,height-2])),axis=1)
        start,end,err = corners[valid,0],moved[valid,0],error[valid]
        flow_count = int(valid.sum())
    # Independent descriptor route for longer/sparse links. Mutual descriptor matches
    # are used only in neighborhoods with observed co-displacement downstream.
    descriptor_count = 0
    if elapsed >= .30 or flow_count < 32:
        for k in (i,j):
            if ('sift',k) not in cache:
                cache['sift',k] = descriptor_frame(grays[k])
        sa,da = cache['sift',i]
        sb,db = cache['sift',j]
        matches = mutual(da,db)
        if matches:
            x,y = np.asarray(matches).T
            aa,bb = sa[x],sb[y]
            if len(start):
                keep = (np.linalg.norm(aa[:,None]-start[None,:],axis=2).min(axis=1)>=4)
                keep &= (np.linalg.norm(bb[:,None]-end[None,:],axis=2).min(axis=1)>=4)
                aa,bb = aa[keep],bb[keep]
            descriptor_count = len(aa)
            start,end,err = np.vstack((start,aa)),np.vstack((end,bb)),np.r_[err,np.full(len(aa),.80)]
    methods = np.r_[np.zeros(flow_count,np.uint8),np.ones(descriptor_count,np.uint8)]
    return start,end,err,methods,{'lk':flow_count,'mutual_sift':descriptor_count}


def describe_groups(start,end,error,methods,mode):
    if len(start)<3:
        return []
    # Common native tiles give a finite set of search regions. No masks, semantics or
    # whole-object boxes are provided. A tile is just an index to candidate correspondences.
    cells = defaultdict(list)
    for n,xy in enumerate(start):
        cells[tuple(map(int,xy//24))].append(n)
    movement = end-start
    groups = []
    for cell,ids in sorted(cells.items()):
        rest = np.asarray(ids)
        while len(rest)>=3:
            if mode=='coherent':
                vectors = movement[rest]
                nearby = np.linalg.norm(vectors[:,None]-vectors[None,:],axis=2)<=1.65
                seed = np.argmax(nearby.sum(axis=1))
                select = nearby[seed]
                chosen = rest[select]
                rest = rest[~select]
            else:
                chosen,rest = rest,[]
            if len(chosen)<3:
                continue
            coordinates = start[chosen]
            # Non-collinear support; identical support points never certify a structure.
            area = cv2.contourArea(cv2.convexHull(coordinates.astype(np.float32)))
            if area < 5:
                continue
            origin = np.median(start[chosen],axis=0)
            delta = np.median(movement[chosen],axis=0)
            spread = float(np.median(np.linalg.norm(movement[chosen]-delta,axis=1)))
            if spread > 2.5:
                continue
            groups.append({'id':len(groups),'tile':list(cell),'before':origin.tolist(),
                           'after':(origin+delta).tolist(),'delta':delta.tolist(),'points':chosen.tolist(),
                           'spread_px':spread,'track_uncertainty_px':float(np.median(error[chosen])),
                           'hull_area_px2':float(area),'descriptor_points':int(methods[chosen].sum()),
                           'scope':'sampled native image structure'})
    return groups


def inside_hull(points,hull):
    return hull is not None and all(cv2.pointPolygonTest(hull,(float(x),float(y)),False)>=0 for x,y in points)


def transform(points,m):
    a = np.asarray(m)
    return np.asarray(points)@a[:,:2].T + a[:,2]


def reference_model(a,b,shape,gray_a,gray_b,phase):
    """Leave a reproducible validation subset out of all global fits."""
    height,width = shape
    if len(a)<20:
        return {'status':'insufficient_matches'},None
    order = np.lexsort((a[:,0],a[:,1]))
    validation = order[::4]
    training = np.delete(order,np.arange(0,len(order),4))
    x,y = a[training].astype(np.float32),b[training].astype(np.float32)
    shift = np.median(y-x,axis=0)
    translation = np.c_[np.eye(2),shift]
    cv2.setRNGSeed(1602)
    similarity,_ = cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.4)
    cv2.setRNGSeed(1602)
    affine,_ = cv2.estimateAffine2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.4)
    phase_row = phase(gray_a,gray_b)
    options,valid = [],[]
    for label,m in [('translation',translation),('similarity',similarity),('affine',affine)]:
        if m is None or not np.isfinite(m).all() or not .45<np.linalg.det(m[:,:2])<2.1:
            continue
        residual = np.linalg.norm(transform(a,m)-b,axis=1)
        hold = residual[validation]
        tested = validation[hold<=1.45]
        before = cv2.convexHull(a[tested].astype(np.float32)) if len(tested)>2 else None
        after = cv2.convexHull(b[tested].astype(np.float32)) if len(tested)>2 else None
        coverage = cv2.contourArea(before)/(height*width) if before is not None else 0.
        ratio = float(np.mean(hold<=1.45))
        tiles = {tuple((p//45).astype(int)) for p in a[tested]}
        error = float(np.median(hold))
        options.append({'name':label,'heldout_count':len(validation),'inlier_fraction':ratio,
                        'area_fraction':coverage,'tiles':len(tiles),'median_error_px':error,
                        'matrix':m.tolist()})
        if ratio>=.60 and coverage>=.20 and len(tiles)>=8 and error<=1.15:
            valid.append((options[-1],before,after))
    out = {'status':'unresolved_mixed_or_weak_reference','candidates':options,'phase_translation':phase_row,
           'training_count':len(training),'validation_count':len(validation)}
    if not valid:
        return out,None
    best = max(r['inlier_fraction'] for r,_,_ in valid)
    model,left,right = next((r,left,right) for r,left,right in valid if r['inlier_fraction']>=best-.06)
    chosen = model | {'before_hull':left[:,0].tolist(),'after_hull':right[:,0].tolist()}
    return out | {'status':'heldout_reference','chosen':chosen},(left,right)


def local_reference(a,b,g,h,fit):
    """Fit an existing M3 bridge on nearby support, excluding both measured groups."""
    p,q = np.asarray([g['before'],h['before']])
    pad = 30
    mask = np.all((a>=np.minimum(p,q)-pad)&(a<=np.maximum(p,q)+pad),axis=1)
    mask[g['points']+h['points']] = False
    outcome,m = fit(a.astype(np.float32),b.astype(np.float32),mask)
    if m is None:
        return None
    points = np.asarray(outcome['fit_points']+outcome['held_points'])
    left = cv2.convexHull(points[:,:2].astype(np.float32))
    right = cv2.convexHull(points[:,2:].astype(np.float32))
    if not (inside_hull([g['before'],h['before']],left)
            and inside_hull([g['after'],h['after']],right)):
        return None
    return {'name':'local_affine','matrix':m.tolist(),'median_error_px':outcome['median_px'],
            'heldout_count':outcome['held_count'],'before_hull':left[:,0].tolist(),'after_hull':right[:,0].tolist()}


def phase_adapter(pair_metrics,params):
    def phase(a,b):
        m = pair_metrics(a,b,params)
        return {k:m[k] for k in ('dx','dy','registration_valid','motion_supported','residual_ratio')}
    return phase
