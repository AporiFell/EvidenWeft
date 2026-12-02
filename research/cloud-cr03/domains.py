"""Alternate M3 support extents over the same short-time correspondence bank."""
import cv2
import numpy as np


def group(a,b,error,method,points,index,scope):
    ids=np.asarray(sorted(points),dtype=int)
    if len(ids)<3:
        return None
    sa,sb=a[ids],b[ids]
    motions=sb-sa
    delta=np.median(motions,axis=0)
    origin=np.median(sa,axis=0)
    spread=np.linalg.norm(motions-delta,axis=1)
    hull=cv2.convexHull(sa.astype(np.float32))
    area=cv2.contourArea(hull)
    if area<5 or np.max(spread)>2.1:
        return None
    return {'id':index,'before':origin.tolist(),'after':(origin+delta).tolist(),'delta':delta.tolist(),
            'points':ids.tolist(),'spread_px':float(np.median(spread)),
            'track_uncertainty_px':float(np.median(error[ids])),'descriptor_points':int(method[ids].sum()),
            'hull_area_px2':float(area),'scope':scope}


def point_domains(a,b,error,methods):
    """Search directly from observed points, with no tile-boundary prerequisite."""
    if len(a)<3:
        return []
    move=b-a
    neighbors=(np.linalg.norm(a[:,None]-a[None,:],axis=2)<=16)
    neighbors &= np.linalg.norm(b[:,None]-b[None,:],axis=2)<=17
    neighbors &= np.linalg.norm(move[:,None]-move[None,:],axis=2)<=1.55
    remaining=np.ones(len(a),dtype=bool)
    result=[]
    while remaining.sum()>=3:
        counts=(neighbors & remaining).sum(axis=1)
        counts[~remaining]=0
        seed=int(np.argmax(counts))
        if counts[seed]<3:
            break
        ids=np.flatnonzero(neighbors[seed]&remaining)
        found=group(a,b,error,methods,ids,len(result),'direct bounded point support')
        if found is None:
            remaining[seed]=False
            continue
        result.append(found)
        remaining[ids]=False
    return result


def joined_domains(groups,a,b,error,methods):
    """Try one bounded expansion per original tile support, preserving abstentions."""
    consumed=set()
    result=[]
    for i,orig in enumerate(groups):
        if i in consumed:
            continue
        first=np.asarray(orig['points'])
        neighbors=[]
        for j in range(i+1,len(groups)):
            other=groups[j]
            if j in consumed or sum(abs(x-y) for x,y in zip(orig['tile'],other['tile'],strict=True))!=1:
                continue
            if np.linalg.norm(np.subtract(orig['delta'],other['delta']))>1.40:
                continue
            second=np.asarray(other['points'])
            d0=np.linalg.norm(a[first,None]-a[second],axis=2)
            d1=np.linalg.norm(b[first,None]-b[second],axis=2)
            close=(d0<=11)&(d1<=11)
            if min(close.any(axis=0).sum(),close.any(axis=1).sum())<2:
                continue
            points=np.r_[first,second]
            if max(np.ptp(a[points],axis=0).max(),np.ptp(b[points],axis=0).max())>40:
                continue
            joined=group(a,b,error,methods,points,len(result),'bounded cross-tile point support')
            if joined:
                neighbors.append((int(close.sum()),j,joined))
        if neighbors:
            _,j,selected=max(neighbors,key=lambda x:(x[0],-x[1]))
            consumed.add(j)
            selected['parents']=[orig['id'],groups[j]['id']]
        else:
            selected=orig|{'id':len(result),'parents':[orig['id']]}
        result.append(selected)
    return result
