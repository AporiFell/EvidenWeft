"""Run the CR-03 measurement on authenticated CR-02 comparison checkpoints."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import resource
from time import perf_counter

import cv2
import numpy as np

from media import HERE,PANEL,legacy
from runner import digest, dump_gzip, read, read_gzip, setup_history
from relation import decode
from measure import relation_rows
from structure import source_tracks
from domains import point_domains,joined_domains
from evolution import build,item_observations,legacy_transitions,witness_pair

BASE='b041c76c49bf9dfe3843d4d4313446313c270641'
CODE=('experiment.py','domains.py','evolution.py')


def load(root,name,profile):
    folder=root/'runs'/profile/name
    result=folder/'comparison.json.gz'
    if not (folder/'done.json').is_file():
        raise ValueError(f'Incomplete CR-02 recipe: {profile}/{name}')
    saved=read(folder/'done.json')
    if digest(result)!=saved['sha256']:
        raise ValueError(f'Comparison checkpoint changed: {name}')
    doc=read_gzip(result)
    source=root/'data/media'/name/'source.mp4'
    if digest(source)!=doc['source_sha256']:
        raise ValueError(f'Encoded source changed: {name}')
    return doc,source,saved['sha256']


def variants(doc,grays,correspond,fit):
    cache={}
    counts=Counter()
    extra=[]
    for item in doc['comparisons']:
        if 'near' not in item['modes']:
            continue
        i,j=item['frame_indices']
        a,b,error,methods,actual=source_tracks(grays,i,j,cache,correspond,item['span_seconds'])
        if actual!=item['correspondence']:
            raise ValueError('Alternate domains must consume the same correspondence bank')
        for key,p in item['points'].items():
            k=int(key)
            if not (np.allclose(a[k],p[0],atol=1e-6,rtol=0) and np.allclose(b[k],p[1],atol=1e-6,rtol=0)):
                raise ValueError('Frozen correspondence positions differ from replay')
        coherent=item['groups']['coherent']
        point=point_domains(a,b,error,methods)
        merged=joined_domains(coherent,a,b,error,methods)
        move=np.linalg.norm(b-a,axis=1)
        active=bool(np.count_nonzero(move>=1.65)>=3)
        groups={'point':point,'joined':merged}
        arm={k:relation_rows(groups[g],a,b,None,None,fit) if active else []
             for k,g in [('U','point'),('J','joined')]}
        used={k for g in point+merged for k in g['points']}
        points={str(k):[a[k].tolist(),b[k].tolist(),'sift' if methods[k] else 'lk',float(error[k])]
                for k in sorted(used)}
        counts.update(f'{x}_structure' for x,gs in groups.items() for _ in gs)
        counts['coherent_structure']+=len(coherent)
        counts['adjacent_joins']+=sum(len(g['parents'])==2 for g in merged)
        extra.append({k:item[k] for k in ('pts','frame_indices','root','modes','source_frame_ids','span_seconds')}
                     |{'groups':groups,'arms':arm,'points':points,'reference':{}})
    return extra,dict(counts)


def evolution(doc,grays):
    mode_rows=defaultdict(list)
    r3=[]
    for item in doc['comparisons']:
        four=list(item_observations(item,'R4'))
        three=list(item_observations(item,'R3')) if 'near' in item['modes'] else []
        witness_pair(item,grays,four+three)
        r3.extend(three)
        for mode in item['modes']:
            mode_rows[mode].extend(four)
        mode_rows['mixed'].extend(four)
    result={k:build(rows) for k,rows in mode_rows.items()}
    result['R3-near']=build(r3)
    return result


def execute(root,paired_root,case,profile):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1602)
    doc,source,upstream=load(paired_root,case,profile)
    target=root/'experiment'/profile/case
    target.mkdir(parents=True,exist_ok=True)
    output=target/'measurements.json.gz'
    done=target/'done.json'
    signature={'base':BASE,'source_sha256':doc['source_sha256'],'cr02_result_sha256':upstream,
               'profile':profile,'recipes':{k:digest(HERE/k) for k in CODE},
               'environment_sha256':digest(paired_root/'environment.json')}
    if done.is_file():
        old=read(done)
        if signature==old['inputs'] and digest(output)==old['sha256']:
            return case,'reused'
        raise ValueError(f'CR-03 checkpoint differs: {case}')
    started=perf_counter()
    stream,rows=legacy.probe(source)
    grays=[cv2.cvtColor(a,cv2.COLOR_BGR2GRAY) for a in decode(source,stream,rows)]
    correspond,fit,_=setup_history(root/'data')
    variant,counts=variants(doc,grays,correspond,fit)
    evol=evolution(doc,grays)
    base=legacy_transitions([x for x in doc['comparisons'] if 'near' in x['modes']])
    result={'case':case,'profile':profile,'source_sha256':doc['source_sha256'],'pts':doc['pts'],
            'time_base':doc['time_base'],'variant':variant,'domain_counts':counts,
            'evolution':evol,'stage16_baseline':base,'native_frames_read':len(grays)}
    dump_gzip(output,result)
    legacy.save(done,{'inputs':signature,'sha256':digest(output),'seconds':perf_counter()-started,
                      'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
    return case,'completed'


def iter_suite(root,archive,suite):
    if suite in ('near','scale'):
        return archive,suite,PANEL[suite]
    return root,'scale',read(root/'data'/f'{suite}.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('suite',choices=['near','scale','development','holdout'])
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--select',nargs='+')
    args=parser.parse_args()
    root=args.root.resolve()
    upstream,profile,case_names=iter_suite(root,args.archive.resolve(),args.suite)
    if args.suite=='holdout':
        from protocol import verify
        verify()
    if args.select:
        if not set(args.select)<=set(case_names):
            raise ValueError('Unknown selected case')
        case_names=args.select
    manifest=root/f'measurement-{args.suite}.json'
    statuses={c:'pending' for c in case_names}
    legacy.save(manifest,statuses)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for name,status in pool.map(execute,[root]*len(case_names),[upstream]*len(case_names),case_names,[profile]*len(case_names)):
            statuses[name]=status
            legacy.save(manifest,statuses)
            print(name,status,flush=True)
