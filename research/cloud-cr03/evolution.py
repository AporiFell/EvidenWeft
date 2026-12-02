"""Join sampled relations using witnessed native point paths, with explicit gaps."""
from collections import defaultdict

import cv2
import numpy as np

CHANGE={'approaching','separating','direction_changed'}
GROUPS={'R1':'spatial','R3':'coherent','R4':'coherent','U':'point','J':'joined'}


def state(rel):
    kind=rel['relation']
    if kind=='relative_position_maintained_on_reference':
        return 'reference_maintained'
    if kind=='relative_position_maintained_while_neighbor_changes':
        return 'stationary_context'
    return kind if kind in CHANGE else 'comotion'


def pack_group(item,ids):
    return [item['points'][str(n)][:2] for n in ids]


def item_observations(item,arm):
    groups=item['groups'][GROUPS[arm]]
    for ordinal,raw in enumerate(item['arms'][arm]):
        pair=[groups[k] for k in raw['groups']]
        yield {'key':ordinal,'pts':item['pts'],'indices':item['frame_indices'],
               'root':item['root'],'groups':raw['groups'],'state':state(raw),
               'relation':raw['relation'],'scope':raw['scope'],
               'reference':raw['local_reference'] or (item['reference'].get('chosen') if raw['reference'] else None),
               'supports':[pack_group(item,g['points']) for g in pair],
               'positions':raw['geometry']['positions'],
               'geometry':raw['geometry'],'priority':sum(len(g['points']) for g in pair)}


def track_bank(grays,i,j,points):
    """Use every intervening native raster, with no interpolation or gap filling."""
    moved=np.asarray(points,np.float32).reshape(-1,1,2)
    path=[moved[:,0].copy()]
    alive=np.ones(len(moved),bool)
    for n in range(i,j):
        newer,ok,appearance=cv2.calcOpticalFlowPyrLK(grays[n],grays[n+1],moved,None,
                                                   winSize=(13,13),maxLevel=2)
        back,reverse,_=cv2.calcOpticalFlowPyrLK(grays[n+1],grays[n],newer,None,
                                             winSize=(13,13),maxLevel=2)
        fb=np.linalg.norm(moved[:,0]-back[:,0],axis=1)
        height,width=grays[n].shape
        inside=((newer[:,0]>3)&(newer[:,0]<np.array([width-4,height-4]))).all(axis=1)
        alive &= (ok[:,0]==1)&(reverse[:,0]==1)&(fb<.70)&(appearance[:,0]<18)&inside
        moved=newer
        path.append(moved[:,0].copy())
    return np.stack(path,axis=1),alive


def witness_pair(item,grays,obs):
    points={}
    for row in obs:
        for g in row['supports']:
            for pair in g:
                points.setdefault(tuple(pair[0]),pair)
    if not points:
        return
    starts=list(points)
    i,j=item['frame_indices']
    paths,alive=track_bank(grays,i,j,starts)
    known={p:path for p,path,ok in zip(starts,paths,alive,strict=True) if ok}
    for row in obs:
        row['paths']=[]
        for g in row['supports']:
            supported=[]
            for p,q in g:
                path=known.get(tuple(p))
                if path is not None and np.linalg.norm(path[-1]-q)<=2.25:
                    supported.append(path.tolist())
            row['paths'].append(supported)
        row['witnessed']=min(map(len,row['paths']))>=2


def shared_paths(left,right,limit=2.1):
    """Match both support groups injectively at the exact shared source address."""
    if left['pts'][1]!=right['pts'][0] or left['indices'][1]!=right['indices'][0]:
        return []
    winners=[]
    for swap in (False,True):
        rhs=right['paths'][::-1] if swap else right['paths']
        found=[]
        claimed=set()
        for l,r in zip(left['paths'],rhs,strict=True):
            if not l or not r:
                break
            a=np.asarray([path[-1] for path in l])
            b=np.asarray([path[0] for path in r])
            d=np.linalg.norm(a[:,None]-b[None,:],axis=2)
            candidates=sorted((d[i,j],int(i),int(j)) for i,j in np.argwhere(d<=limit))
            used0,used1,links=set(),set(),[]
            for _,i,j in candidates:
                p=tuple(b[j])
                if i not in used0 and j not in used1 and p not in claimed:
                    used0.add(i)
                    used1.add(j)
                    claimed.add(p)
                    links.append((i,j))
            if len(links)<2:
                break
            found.append(links)
        if len(found)==2:
            winners.append((sum(map(len,found)),swap,found))
    if not winners:
        return []
    if len(winners)==2:
        return []  # Ambiguous orientation is an explicit abstention.
    return winners[0][1:]


def compatible(left,right):
    if left['state']==right['state'] or {left['state'],right['state']} <= {'stationary_context','reference_maintained'}:
        return False
    if 'reference_maintained' in (left['state'],right['state']):
        return False  # Keep reference support queryable without calling it a relationship change.
    for row in (left,right):
        if row['reference'] and row['state'] in CHANGE:
            if np.linalg.norm(np.subtract(row['geometry']['relative_vector_after_xy'],
                                          row['geometry']['image_relative_vector_after_xy']))>2.25:
                return False  # The two states are not in a compatible image-plane scope.
    return True



def build(rows):
    endpoint=defaultdict(list)
    rejected=0
    for obs in rows:
        if obs['witnessed']:
            endpoint[obs['pts'][0]].append(obs)
        else:
            rejected+=1
    joined=[]
    long=[]
    attempts=0
    for left in rows:
        if not left['witnessed']:
            continue
        for right in endpoint[left['pts'][1]]:
            if not compatible(left,right):
                continue
            attempts+=1
            link=shared_paths(left,right)
            if not link:
                continue
            swap,matches=link
            order=[1,0] if swap else [0,1]
            lhs=[[left['paths'][g][i] for i,j in m] for g,m in enumerate(matches)]
            rhs=[[right['paths'][order[g]][j] for i,j in m] for g,m in enumerate(matches)]
            record={'pts':left['pts']+[right['pts'][1]],'states':[left['state'],right['state']],
                    'roots':[left['root'],right['root']],'keys':[left['key'],right['key']],
                    'shared_point_counts':[len(m) for m in matches],
                    'paths':[lhs,rhs],'scope':'discrete source observations; intermediate point support only'}
            joined.append(record)
            for third in endpoint[right['pts'][1]]:
                if not compatible(right,third):
                    continue
                extension=shared_paths(right,third)
                if not extension:
                    continue
                second_swap,third_links=extension
                lookup=[dict(links) for links in third_links]
                propagated=[[(i,j,lookup[order[g]][j]) for i,j in m if j in lookup[order[g]]]
                            for g,m in enumerate(matches)]
                if min(map(len,propagated))<2:
                    continue
                paths=[[[left['paths'][g][i] for i,j,k in m] for g,m in enumerate(propagated)],
                       [[right['paths'][order[g]][j] for i,j,k in m] for g,m in enumerate(propagated)],
                       [[third['paths'][1-order[g] if second_swap else order[g]][k] for i,j,k in m]
                        for g,m in enumerate(propagated)]]
                long.append(record|{'pts':record['pts']+[third['pts'][1]],
                                    'states':record['states']+[third['state']],
                                    'roots':record['roots']+[third['root']],
                                    'keys':record['keys']+[third['key']],
                                    'shared_point_counts':[len(m) for m in propagated],'paths':paths})
                break
    return {'chains':joined,'extended':long,'unwitnessed_relations':rejected,'join_attempts':attempts}


def legacy_transitions(items):
    from evidence import transitions
    return transitions(items)
