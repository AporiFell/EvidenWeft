"""M5 image-plane relations using M3 comparison records and native addresses."""
from itertools import combinations
from math import atan2, degrees

import numpy as np

from structure import describe_groups, inside_hull, local_reference, reference_model, transform


def signed_angle(v,w):
    return degrees(atan2(v[0]*w[1]-v[1]*w[0], v@w))


def geometry(before,after,origin,reference=None):
    a = np.asarray(before,np.float64)
    b = np.asarray(after,np.float64)
    shift = np.asarray(origin,np.float64)
    a,b = a-shift,b-shift
    vector = a[0]-a[1]
    final = b[0]-b[1]
    move = b-a
    if reference is not None:
        matrix = np.asarray(reference['matrix'])
        back = np.linalg.inv(np.vstack((matrix,[0.,0.,1.])))[:2]
        b = transform(b+shift,back)-shift
    v1 = b[0]-b[1]
    measured = v1-vector
    d0,d1 = np.linalg.norm(vector),np.linalg.norm(v1)
    return {'positions':[a.tolist(),(a+move).tolist()],'displacements_xy':move.tolist(),
            'displacement_magnitudes':np.linalg.norm(move,axis=1).tolist(),
            'displacement_directions_deg':[degrees(atan2(y,x)) if abs(x)+abs(y)>1e-7 else None for x,y in move],
            'relative_vector_before_xy':vector.tolist(),'relative_vector_after_xy':v1.tolist(),
            'image_relative_vector_after_xy':final.tolist(),
            'delta_xy':measured.tolist(),'distance_before_px':float(d0),'distance_after_px':float(d1),
            'distance_delta_px':float(d1-d0),'angle_delta_deg':signed_angle(vector,v1),
            'relative_change_px':float(np.linalg.norm(measured))}


def motion_label(g,error):
    relative = g['relative_change_px']
    radial = g['distance_delta_px']
    if relative<=max(1.,error*.85):
        if min(g['displacement_magnitudes'])>=2.0:
            return 'relative_position_maintained_with_motion'
        return None
    if relative<max(2.25,error*1.7):
        return None
    if abs(radial)>=max(1.6,relative*.50,error*1.2):
        return 'separating' if radial>0 else 'approaching'
    return 'direction_changed'


def relation_rows(groups,a,b,reference,hulls,fit):
    candidates = []
    moving=[g['before'] for g in groups if np.linalg.norm(g['delta'])>=2.25]
    for u,v in combinations(groups,2):
        before = np.asarray([u['before'],v['before']])
        after = np.asarray([u['after'],v['after']])
        distance = np.linalg.norm(before[0]-before[1])
        if distance<15 or distance>112:
            continue
        raw_motion = max(np.linalg.norm(u['delta']),np.linalg.norm(v['delta']))
        stationary_context = raw_motion<1.3 and moving and np.min(
            np.linalg.norm(np.asarray(moving)-before.mean(axis=0),axis=1))<52
        if raw_motion<1.65 and not stationary_context:
            continue
        quality = u['spread_px']+v['spread_px']+u['track_uncertainty_px']+v['track_uncertainty_px']
        # A changed two-group pairing and an equally moving pairing may be retained.
        # Similarity ranks proposals within this proof scope only.
        score = (min(len(u['points']),len(v['points']))**.65
                 / ((1.+quality)*(22.+distance)**.55))
        candidates.append((score,u,v,before,after,quality,stationary_context))
    posed = []
    active = {}
    stationary_count=0
    for score,u,v,before,after,quality,stationary_context in sorted(candidates,key=lambda c:-c[0]):
        if stationary_context and stationary_count>=2:
            continue
        if max(active.get(u['id'],0),active.get(v['id'],0))>=2:
            continue
        ref=None
        semantics='image_plane'
        if reference is not None:
            if hulls is not None and inside_hull(before,hulls[0]) and inside_hull(after,hulls[1]):
                ref=reference['chosen']
            elif not posed or len(posed)<8:
                ref=local_reference(a,b,u,v,fit)
            semantics='validated_reference_coordinates' if ref is not None else 'image_plane_reference_unresolved'
        out=geometry(before,after,(0.,0.),ref)
        kind=motion_label(out,quality+(ref['median_error_px'] if ref else 0.))
        if kind is None and stationary_context and out['relative_change_px']<=1.1:
            kind='relative_position_maintained_while_neighbor_changes'
        if kind is None:
            continue
        stationary_count+=bool(stationary_context)
        if ref and kind=='relative_position_maintained_with_motion':
            residual = np.asarray(out['positions'][1])-transform(out['positions'][0],ref['matrix'])
            kind = ('relative_position_maintained_on_reference' if np.linalg.norm(residual,axis=1).max()<1.75
                    else 'relative_position_maintained_off_reference')
        active[u['id']]=active.get(u['id'],0)+1
        active[v['id']]=active.get(v['id'],0)+1
        posed.append({'groups':[u['id'],v['id']],'relation':kind,'geometry':out,
                      'reference':ref['name'] if ref else None,
                      'local_reference':ref if ref and ref['name']=='local_affine' else None,
                      'uncertainty_px':quality,'scope':semantics})
        if len(posed)>=18:
            break
    return posed


def branch_measurements(a,b,error,methods,gray_a,gray_b,fit,phase,active):
    plain = describe_groups(a,b,error,methods,'spatial')
    r1 = relation_rows(plain,a,b,None,None,fit) if active else []
    grouped = describe_groups(a,b,error,methods,'coherent')
    r3 = relation_rows(grouped,a,b,None,None,fit) if active else []
    if active:
        reference,hulls=reference_model(a,b,gray_a.shape,gray_a,gray_b,phase)
        r4=relation_rows(grouped,a,b,reference,hulls,fit)
    else:
        reference={'status':'no_measured_motion'}
        r4=[]
    return plain,grouped,r1,r3,r4,reference


def centered_arm(groups, rows, width, height):
    origin = [(width-1)/2,(height-1)/2]
    lookup={g['id']:g for g in groups}
    result=[]
    errors=[]
    for r in rows:
        u,v=(lookup[k] for k in r['groups'])
        out=geometry([u['before'],v['before']],[u['after'],v['after']],origin)
        errors.append(float(np.max(np.abs(np.asarray(out['delta_xy'])-r['geometry']['delta_xy']))))
        result.append(r|{'geometry':out})
    return origin,result,max(errors,default=0.)
