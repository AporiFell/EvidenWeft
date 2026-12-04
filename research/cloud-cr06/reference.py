"""Run the frozen visual primitives on exact clocks and retain applicability receipts."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
import gzip
import json
from math import hypot
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / 'cloud-cr05'))
from replay import read, dump, unique

DIMS = tuple(f'D{i}' for i in range(1,7))
THEORY = {'T':{'D6'},'D1':{'D1'},'D2':{'D2'},'D3':{'D1','D3'},'D4':{'D4'},'D5':{'D5'},
          'D6':{'D6'},'union':set(DIMS),'display':set(DIMS)}
CARRIERS = ('T','D1','D3','D4','D5','D6')
EXTRA = (('cr01','approach-00'),('cr01','quiet-00'),('cr02/data','cr02-layered-0'),
         ('cr03/data','cr03-join-0-episode'))
PINS = read(HERE/'method.json')['pins']


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def pt(frame_id):
    return int(frame_id.split(':')[2])


def published(legacy):
    plugin=(legacy/'runtime/plugin').resolve()
    history=(legacy/'history').resolve()
    sys.path[:0]=[str(p) for p in (plugin/'python',plugin/'vendor/P2_24',history/'benchmark',history)]
    from stage14_scan import tree_identity
    assert tree_identity(plugin)==PINS['release_tree_linux_sha256']
    cv2.setNumThreads(1)
    from if16_research import nominate as engine
    from if16_research.select import merge,display
    from p1.core import Parameters,quality
    return engine,merge,display,Parameters(),quality


def source_frames(path,quality):
    doc=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_streams',
        '-show_entries','frame=pts,pts_time:stream=width,height,time_base','-of','json',path]))
    stream=doc['streams'][0]
    w,h=stream['width'],stream['height']
    assert (w,h)==(320,180), 'Pinned synthetic 320×180 fixture family'
    data=subprocess.check_output(['ffmpeg','-v','error','-xerror','-threads','1','-filter_threads','1','-noautorotate',
        '-i',path,'-map','0:v:0','-vf','format=rgb24','-fps_mode','passthrough','-f','rawvideo','-'])
    pixels=np.frombuffer(data,np.uint8).reshape(-1,h,w,3)
    frames=[]
    for i,(m,rgb) in enumerate(zip(doc['frames'],pixels,strict=True)):
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        frames.append({'sample':i,'source_frame':i,'pts':m['pts'],'t':float(m['pts_time']),
                       'time_base':stream['time_base'],'rgb':bgr,'gray':gray,'rgb_sha256':sha256(rgb).hexdigest()} | quality(gray))
    assert all(a['pts']<b['pts'] and a['t']<b['t'] for a,b in zip(frames,frames[1:]))
    return frames,stream


def by_window(frames):
    groups=defaultdict(list)
    for row in frames:
        groups[int(row['t']//30)].append(row)
    return groups


def perform(engine, source, frames, maximum_gap):
    """Run once and reuse the original six emission rules and ordinary component gate."""
    if not frames:
        return {},{d:[] for d in DIMS},{}
    cfg=engine.RULES['local']
    keys=[engine.frame_key(source,f) for f in frames]
    at={id(f['gray']):f['t'] for f in frames}
    attempts=Counter()
    prior_register=engine.register

    def register(left,right,*args):
        attempts['neighborhood_requested']+=1
        if abs(at[id(left)]-at[id(right)])>maximum_gap:
            attempts['neighborhood_gap_skipped']+=1
            return None
        attempts['neighborhood_computed']+=1
        return prior_register(left,right,*args)

    # All components passing the existing component gate are available to the
    # existential D1/D3 references. The frozen emitter still sees its usual cap.
    with patch.object(engine,'register',register):
        foreground=engine.foreground(frames,keys,cfg|{'maximum_regions_per_frame':frames[0]['gray'].size})
    limited=[row|{'candidates':row['candidates'][:cfg['maximum_regions_per_frame']]} for row in foreground]
    motion={i:engine.pair_metrics(a['gray'],b['gray'],engine.Parameters())
            for i,(a,b) in enumerate(zip(frames,frames[1:]),1) if b['t']-a['t']<=maximum_gap}
    with patch.object(engine,'foreground',lambda *_:limited),patch.object(engine,'charts',lambda _:motion):
        standard,_,_=engine.nominate(frames,source)
    possible=defaultdict(list)
    engine.object_observations(possible,frames,keys,foreground,cfg)
    references=standard|{d:[n|{'frame_id':keys[n['sample']]} for n in possible[d]] for d in ('D1','D3')}

    positive={d:defaultdict(list) for d in DIMS}
    for d,rows in references.items():
        for row in rows:
            positive[d][row['sample']].append(row)
    spatial={i:row for i,row in enumerate(foreground)}
    config=sha256(json.dumps([keys,str(maximum_gap),PINS['release_tree_linux_sha256']],separators=(',',':')).encode()).hexdigest()
    scope={'context_id':config,'pts':[frames[0]['pts'],frames[-1]['pts']],
           'time_base':frames[0]['time_base'],'neighbors':cfg['neighbor_offset'],
           'maximum_gap_seconds':maximum_gap if np.isfinite(maximum_gap) else None}
    pts_rows={}
    for i,f in enumerate(frames):
        incoming=motion.get(i)
        pair_candidates=(i,i+1)
        retained_pairs=[j for j in pair_candidates if j in motion and min(frames[j-1]['sharpness'],frames[j]['sharpness'])>=8]
        valid_pairs=[j for j in retained_pairs if motion[j]['registration_valid']
                     and hypot(motion[j]['dx'],motion[j]['dy'])<=cfg['max_registration_px']]
        good_neighborhood=spatial[i]['state'] not in ('quality_abstention','registration_abstention')
        applicability={'D1':good_neighborhood,'D3':good_neighborhood,
                       'D2':bool(valid_pairs),'D4':i in retained_pairs and incoming['registration_valid'],
                       'D5':good_neighborhood or bool(retained_pairs),'D6':True}
        roots=lambda j:f'{keys[j-1]}|{keys[j]}:phase_motion'
        neighborhoods=[spatial[i]['root']] if spatial[i].get('root') else []
        deps=[x['frame_id'] for x in spatial[i]['comparisons']]
        cells={}
        for d in DIMS:
            values=positive[d][i]
            support=sorted({p for row in values for p in row['evidence_root_ids']})
            candidates=(neighborhoods if d in ('D1','D3') else
                        [roots(j) for j in retained_pairs] if d in ('D2','D5') else
                        [roots(i)] if d=='D4' and i in retained_pairs else
                        [keys[i]] if d=='D6' else [])
            if d=='D5':
                candidates+=neighborhoods
            basis=sorted({pt(p) for row in values for p in row['comparison_frame_ids']})
            if d in ('D1','D3','D5'):
                basis.extend(pt(v) for v in deps)
            if d in ('D2','D4','D5'):
                eligible=[j for j in retained_pairs if d!='D4' or j==i]
                basis.extend(frames[k]['pts'] for j in eligible for k in (j-1,j))
            boxes=[row['applicable_region'] for row in values if row['applicable_region'] is not None]
            cells[d]={'value':True if values else False if applicability[d] else None,
                      'roots':support or candidates,'compare_pts':sorted(set(basis)),
                      'boxes':boxes,'roles':sorted({row['role'] for row in values}),
                      'strength':max((row['priority_within_dimension'] for row in values),default=None)}
        pts_rows[f['pts']]={'clock':[f['source_frame'],f['t']], 'rgb_sha256':f['rgb_sha256'],
                            'scope':config,'properties':cells,
                            'neighborhood_state':spatial[i]['state'],
                            'incoming_gap_seconds':f['t']-frames[i-1]['t'] if i else None}
    attempts['pair_computed']=len(motion)
    attempts['pair_gap_skipped']=len(frames)-1-len(motion)
    attempts['analysis_frames']=len(frames)
    return pts_rows, standard, {'scope':scope,'operations':dict(attempts)}


def time_pool(frames):
    result=[]
    tick=frames[0]['t']
    for f in frames:
        if f['t']+1e-9>=tick:
            result.append(f['pts'])
            tick=frames[0]['t']+(int((f['t']-frames[0]['t']+1e-8)*5)+1)/5
    return unique([*result,frames[-1]['pts']])


def intersection(a,b):
    return a[0]<b[0]+b[2] and b[0]<a[0]+a[2] and a[1]<b[1]+b[3] and b[1]<a[1]+a[3]


def ranges(measured,frames,pools):
    by_pts={f['pts']:f for f in frames}
    midpoint=(frames[0]['t']+frames[-1]['t'])/2
    result=[]
    for carrier in ('D1','D2'):
        for half in (0,1):
            candidates=[p for p in pools[carrier] if (by_pts[p]['t']>=midpoint)==half
                        and measured[p]['properties'][carrier]['boxes']]
            if not candidates:
                continue
            p=max(candidates,key=lambda p:(measured[p]['properties'][carrier]['strength'],-p))
            ref=measured[p]['properties'][carrier]
            ts=[by_pts[q]['t'] for q in [p,*ref['compare_pts']]]
            lo,hi=min(ts)-.35,max(ts)+.35
            roi=ref['boxes'][0]
            potential=[q for q in measured if lo<=by_pts[q]['t']<=hi]
            for attribute in ('D1','D2','D3'):
                passed=[q for q in potential if any(intersection(roi,b) for b in measured[q]['properties'][attribute]['boxes'])]
                unresolved=[q for q in potential if measured[q]['properties'][attribute]['value'] is None]
                result.append({'carrier':carrier,'seed_pts':p,'property':attribute,
                    'range_seconds':[max(lo,frames[0]['t']),min(hi,frames[-1]['t'])], 'roi':roi,
                    'investigated_pts':potential,'seed_roots':ref['roots'],'passed':passed,'unknown':unresolved,
                    'retained':sorted(set(passed)&set(pools[carrier])), 'new':sorted(set(passed)-set(pools[carrier])),
                    'cost':{'new_kernel_calls':0,'reused_context_roots':len({(measured[q]['scope'],r)
                          for q in potential for r in measured[q]['properties'][attribute]['roots']})}})
    return result


def one(legacy,out,case,path,frozen,cohort):
    engine,merge,display,parameters,quality=published(legacy)
    source_sha=digest(path)
    result_file=out/'measurements'/f'{case}.json.gz'
    if result_file.exists():
        status=read(result_file)
        assert status['sha256']==source_sha and status['measurement_recipe_sha256']==digest(Path(__file__))
        return case
    started=perf_counter()
    frames,stream=source_frames(path,quality)
    source={'sha256':source_sha,'time_base':stream['time_base'],'path':str(path)}
    windows,standard,measured=[],defaultdict(list),{}
    for window,rows in by_window(frames).items():
        snap,nom,scope=perform(engine,source,rows,float('inf'))
        measured.update(snap)
        ordered={d:[r|{'sample':rows[r['sample']]['source_frame'],'analysis_window':window} for r in val]
                 for d,val in nom.items()}
        if frozen and frozen.exists():
            actual=read(frozen/'checkpoints'/f'window-{window}.json')['channels']
            assert actual==ordered,(case,window,'Frozen nominations changed')
        for d,v in ordered.items():
            standard[d].extend(v)
        windows.append(scope)
    lib=merge(frames,source,standard)
    shown,_=display(frames,lib,standard,budget=8)
    pools={d: sorted({pt(n['frame_id']) for n in standard[d]}) for d in DIMS}
    pools.update(T=time_pool(frames),union=[r['pts'] for r in lib],display=[frames[i]['pts'] for i in shown])
    sparse={}
    cached={}
    for name in ('T',*DIMS,'display'):
        chosen=tuple(pools[name])
        if chosen not in cached:
            snap,schedules={},[]
            for rows in by_window([f for f in frames if f['pts'] in set(chosen)]).values():
                new,_,detail=perform(engine,source,rows,parameters.max_gap_s)
                snap.update(new)
                schedules.append(detail)
            cached[chosen]={'points':snap,'schedules':schedules}
        sparse[name]=cached[chosen]
    if pools['D2']:
        native_by_id={f['pts']:f for f in frames}
        recursive={}
        for first,second in (('D1','D3'),('D3','D1')):
            keep=[p for p in pools['D2'] if measured[p]['properties'][first]['value'] is True]
            snap,schedules={},[]
            for _,rows in by_window([native_by_id[p] for p in keep]).items():
                new,_,detail=perform(engine,source,rows,parameters.max_gap_s)
                snap.update(new)
                schedules.append(detail)
            recursive[first+'_'+second]={'first_pts':keep,'second_property':second,
                                         'points':snap,'schedules':schedules}
    else:
        recursive={}
    data={'case':case,'cohort':cohort,'sha256':source_sha,'time_base':stream['time_base'],
          'shape':[stream['width'],stream['height']],'archive_comparison_checked':bool(frozen and frozen.exists()),
          'measurement_recipe_sha256':digest(Path(__file__)),'engine_sha256':digest(Path(engine.__file__)),
          'clock':[f['pts'] for f in frames],'nominations':standard,'pools':pools,'native':measured,'windows':windows,
          'sparse':sparse,'sparse_identical_input_aliases':len(sparse)-len(cached),'recursive_sparse':recursive,
          'ranges':ranges(measured,frames,pools),'wall_seconds':perf_counter()-started}
    dump(result_file,data)
    print(case,len(frames),'exact frames',bool(frozen and frozen.exists()),flush=True)
    return case


def all_cases(scratch,out,phase,select,jobs):
    legacy=scratch/'cr04'
    roots=[legacy,scratch/'cr05/new'] if phase=='exposed' else [out/'new']
    names=[]
    for root in roots:
        splits=('development','holdout') if root==legacy else ('holdout',)
        for split in splits:
            for case in read(root/f'{split}.json'):
                names.append((root,case))
    if phase=='exposed':
        names.extend((scratch/root,case) for root,case in EXTRA)
    cases=[]
    for root,id in names:
        if select and id not in select:
            continue
        file=root/'media'/id/'source.mp4'
        frozen=root/'predictions'/id/'C'
        cases.append((legacy,out,id,file,frozen,phase))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(one,*case) for case in cases]
        for f in futures:
            f.result()


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scratch',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('phase',choices=('exposed','holdout'))
    cli.add_argument('--select',nargs='+')
    cli.add_argument('--jobs',type=int,default=3)
    a=cli.parse_args()
    all_cases(a.scratch.resolve(),a.out.resolve(),a.phase,a.select,a.jobs)
