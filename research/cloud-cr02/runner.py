"""CR-02 native-clock execution with CR-01-style per-video checked receipts."""
import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np

from fixtures import HERE, legacy
from measure import branch_measurements, centered_arm
from structure import phase_adapter, source_tracks

PROFILES = {'near':('near',), 'scale':('5fps','10fps','adjacent','near','long')}
BASE = 'fb94fb0047e40420102c82f4ed447027de5c3df6'
RESEARCH = '5574ccdae650d66c6c9a3977960c28120fcae67d'
FILES = ('runner.py','structure.py','measure.py')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as handle:
        return __import__('hashlib').file_digest(handle,'sha256').hexdigest()


def dump_gzip(path, obj):
    temp=path.with_suffix('.pending')
    with temp.open('wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as output:
            output.write(json.dumps(obj,separators=(',',':'),allow_nan=False).encode())
    temp.replace(path)


def read_gzip(path):
    with gzip.open(path,'rt',encoding='utf-8') as handle:
        return json.load(handle)


def nearest(clock,i,j,span):
    wanted=clock[j]-span
    k=bisect_left(clock,wanted,i,j)
    return min({max(i,k-1),min(k,j-1)},key=lambda p:(abs(clock[p]-wanted),p))


def coarse(clock, fps):
    chosen=[0]
    t=clock[0]+1/fps
    for i,seconds in enumerate(clock[1:],1):
        if seconds+1e-9>=t:
            chosen.append(i)
            t=clock[0]+len(chosen)/fps
            while t<=seconds+1e-9:
                t+=1/fps
    if chosen[-1]!=len(clock)-1:
        chosen.append(len(clock)-1)
    return chosen


def comparison_plan(rows, profile):
    clock=[r['seconds'] for r in rows]
    window=[int(t//30) for t in clock]
    plan={m:[] for m in PROFILES[profile]}
    for mode in plan:
        if mode in ('5fps','10fps','adjacent'):
            picked=coarse(clock,int(mode[:-3])) if mode!='adjacent' else list(range(len(rows)))
            plan[mode]=[(i,j) for i,j in zip(picked,picked[1:]) if window[i]==window[j]]
            continue
        span=.20 if mode=='near' else .45
        earliest=0
        for j in range(1,len(clock)):
            if window[j]!=window[j-1]:
                earliest=j
            if clock[j]-clock[earliest]<span*.75-1e-8:
                continue
            i=nearest(clock,earliest,j,span)
            plan[mode].append((i,j))
    return plan


def setup_history(data):
    hist=data/'history'
    runtime=data/'runtime/plugin'
    # Keep the nominal algorithm pinned to the signed Git/archive code.
    sys.path[:0]=[str(runtime/'python'),str(runtime/'vendor/P2_24'),str(hist/'benchmark')]
    from local_observation import correspond, fit
    from p1.core import Parameters, pair_metrics
    return correspond,fit,phase_adapter(pair_metrics,Parameters())


def worker(root, case, profile):
    import resource
    began=perf_counter()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1602)
    data=root/'data'
    video=data/'media'/case/'source.mp4'
    source=digest(video)
    out=root/'runs'/profile/case
    out.mkdir(parents=True,exist_ok=True)
    done=out/'done.json'
    output=out/'comparison.json.gz'
    expected={'source_sha256':source,'profile':profile,'cr01':BASE,'historical':RESEARCH,
              'code':{k:digest(HERE/k) for k in FILES},'environment':read(root/'environment.json'),
              'm3_sources':{k:digest(data/'runtime/plugin'/k) for k in
                            ('python/local_observation.py','python/if14_anchor.json','vendor/P2_24/p1/core.py')}}
    if done.is_file():
        saved=read(done)
        if saved['inputs']==expected and output.is_file() and saved['sha256']==digest(output):
            return
        raise ValueError(f'Checkpoint drift at {out}; use a new output directory or remove the stale receipt.')
    correspond,fit,phase=setup_history(data)
    from relation import decode  # CR-01 native decoder
    stream,clock=legacy.probe(video)
    rasters=decode(video,stream,clock)
    grays=[cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) for image in rasters]
    plan=comparison_plan(clock,profile)
    scheduled=sorted({pair for links in plan.values() for pair in links})
    modes_by_pair={pair:[] for pair in scheduled}
    for mode,links in plan.items():
        for pair in links:
            modes_by_pair[pair].append(mode)
    cache={}
    items=[]
    for i,j in scheduled:
        p,q=clock[i],clock[j]
        dt=q['seconds']-p['seconds']
        a,b,uncertainty,methods,counts=source_tracks(grays,i,j,cache,correspond,dt)
        motion=np.linalg.norm(b-a,axis=1)
        active=bool(len(motion) and np.count_nonzero(motion>=1.65)>=3)
        plain,coherent,r1,r3,r4,reference=branch_measurements(a,b,uncertainty,methods,grays[i],grays[j],fit,phase,active)
        center=[(stream['width']-1)/2,(stream['height']-1)/2]
        # R2 shares proposal and group identities; its representation can be reconstructed exactly.
        _,_,max_error=centered_arm(plain,r1,stream['width'],stream['height'])
        roots=[f'{source}:{x["frame"]}:{x["pts"]}:{stream["time_base"]}' for x in (p,q)]
        # Store only actual group support points and preserve their original reference indices.
        useful={k for g in plain+coherent for k in g['points']}
        items.append({'pts':[p['pts'],q['pts']],'frame_indices':[i,j],
                      'seconds':[p['seconds'],q['seconds']],'span_seconds':dt,'modes':modes_by_pair[i,j],
                      'source_frame_ids':roots,'root':'|'.join(roots)+':cr02_correspondence',
                      'state':'measured' if len(a)>=3 else 'insufficient_correspondence',
                      'correspondence':counts,
                      'points':{k:[a[k].tolist(),b[k].tolist(),'sift' if methods[k] else 'lk',
                                   float(uncertainty[k])] for k in sorted(useful)},
                      'groups':{'spatial':plain,'coherent':coherent},
                      'arms':{'R1':r1,'R3':r3,'R4':r4},
                      'R2':{'center_xy':center,'maximum_relative_delta_difference_px':max_error,
                            'same_rows_as':'R1'},'reference':reference})
    doc={'version':1,'case':case,'asset_id':f'ew-{source}','source_sha256':source,
         'time_base':stream['time_base'],'native_size':[stream['width'],stream['height']],
         'source_frame_count':len(clock),'native_rasters_decoded':len(rasters),'pts':[x['pts'] for x in clock],
         'status':'completed','comparison_counts':{m:len(links) for m,links in plan.items()},
         'comparisons':items}
    dump_gzip(output,doc)
    legacy.save(done,{'inputs':expected,'sha256':digest(output),'bytes':output.stat().st_size,
                      'actual_unique_comparisons':len(items),'seconds':perf_counter()-began,
                      'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      'peak_child_rss_bytes':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024})


def schedule(root, suite, profile, jobs, select):
    env={'platform':platform.platform(),'python':platform.python_version(),'numpy':np.__version__,
         'opencv':cv2.__version__,'hash_seed':0,'opencv_threads':1}
    for cmd in ('ffmpeg','ffprobe'):
        env[cmd]=subprocess.check_output([cmd,'-version'],text=True).splitlines()[0]
    location=root/'environment.json'
    if location.is_file() and read(location)!=env:
        raise ValueError('Input environment changed; create a new output root')
    if not location.is_file():
        legacy.save(location,env)
    cases=read(root/'data'/f'{suite}.json')
    if select:
        if not set(select)<=set(cases) or len(set(select))!=len(select):
            raise ValueError('Selected cases must be unique members of the suite')
        cases=select
    statuses={k:'pending' for k in cases}
    manifest=root/f'run-{suite}-{profile}.json'
    legacy.save(manifest,statuses)
    env=os.environ|{'PYTHONHASHSEED':'0','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    def case(name):
        log=root/'logs'/profile/f'{name}.log'
        log.parent.mkdir(parents=True,exist_ok=True)
        args=[sys.executable,'-B',str(HERE/'runner.py'),str(root),'--profile',profile,'--worker',name]
        try:
            with log.open('w') as handle:
                rc=subprocess.run(args,env=env,stdout=handle,stderr=subprocess.STDOUT,timeout=1800).returncode
        except subprocess.TimeoutExpired:
            return name,'timeout'
        return name,'completed' if rc==0 else f'failed:{rc}'
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name,status in pool.map(case,cases):
            statuses[name]=status
            legacy.save(manifest,statuses)
            print(name,status,flush=True)
    return int(any(s!='completed' for s in statuses.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--suite',default='inherited-smoke')
    parser.add_argument('--profile',choices=PROFILES,default='near')
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--select',nargs='+')
    parser.add_argument('--worker',help=argparse.SUPPRESS)
    options=parser.parse_args()
    if options.suite=='new-holdout':
        from freeze import verify
        verify()
    if options.worker:
        worker(options.root.resolve(),options.worker,options.profile)
    else:
        sys.exit(schedule(options.root.resolve(),options.suite,options.profile,options.jobs,options.select))
