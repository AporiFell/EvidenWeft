"""Build an offline catalogue and source-bound observations from existing algorithms."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.extend(str(HERE.parent / p) for p in ('cloud-cr01','cloud-cr02','cloud-cr03'))
from fixture import probe
from relation import fit_point_support
from runner import comparison_plan, dump_gzip
from structure import describe_groups, phase_adapter, reference_model, source_tracks
from measure import relation_rows
from evolution import build, item_observations, witness_pair

PRODUCTS = ('catalog.json','index.json','manifest.json','wave.json','routes.json')
OPTIONS = ('R0','R3','R4','E','spatial')
COORDINATE_SCOPE = 'unrotated 320-wide analysis pixels; native pixel center = (grid+.5)*native/grid-.5'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    with path.open('x',encoding='utf8') as out:
        json.dump(value,out,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def source_file(case, assets):
    source = case['sha256']
    return next(Path(p).resolve() for p in assets[source]['local_aliases']
                if Path(p).is_file() and digest(Path(p)) == source)


def dense_index(source, runtime, archived, history_catalog, out):
    """Use the Stage 14 full-source driver and the verified published implementation."""
    sys.path[:0] = [str(runtime/'python'),str(runtime/'vendor/P2_24'),str(archived/'benchmark'),str(archived)]
    from stage14_scan import arm_run
    from navigation import build as build_wave
    from run import tree_identity
    assert tree_identity(runtime) == read(ROOT/'benchmark/B0.json')['runtime_tree_sha256']
    stream, clock = probe(source)
    arm_run(runtime,source,clock,stream,'C',out)
    receipt = read(out/'receipt.json')
    assert [r['pts'] for r in receipt['pool']] == [r['pts'] for r in clock]
    cat = read(out/'catalog.json')
    if history_catalog:
        assert cat['frames'] == read(history_catalog)['frames'], 'Stage 14 C rows differ'
    src = cat['source']
    pool = [r | {'seconds': r['t'], 'frame_id':f'{src["sha256"]}:{r["source_frame"]}:{r["pts"]}:{src["time_base"]}',
                 'in_catalog':r['pts'] in set(receipt['catalogue_pts'])} for r in receipt['pool']]
    wave = build_wave(cat['frames'],src,{'sampling':{'fps':1 / np.median(np.diff([p['t'] for p in pool])) if len(pool)>1 else 1}})
    write(out/'wave.json',wave)
    write(out/'manifest.json',{'video_sha256':src['sha256'],'video_path':str(source),'bytes':source.stat().st_size,
          **{k:src[k] for k in ('probe','time_base','start','end','source_frame_count')},
          'duration_seconds':src['end']-src['start'],'sampled_frame_count':len(pool),'catalog_frame_count':len(cat['frames']),
          'pool':pool,'catalog_path':str(out/'catalog.json'),'wave_path':str(out/'wave.json'),
          'index_path':str(out/'index.json'),'analysis_path':str(out/'checkpoints'),
          'sampling':{'kind':'all_real_pts','fps':None,'downgrade':None},'disabled_dimensions':[]})


def raster_stream(video, size, n):
    width,height = size
    length = width*height*3
    cmd = ['ffmpeg','-v','error','-xerror','-threads','1','-filter_threads','1','-noautorotate','-i',str(video),
           '-map','0:v:0','-vf',f'scale={width}:{height},format=bgr24','-fps_mode','passthrough','-f','rawvideo','pipe:1']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as reader:
        try:
            for i in range(n):
                raw = reader.stdout.read(length)
                if len(raw)!=length:
                    raise ValueError(f'Raster clock mismatch at index {i}')
                yield np.frombuffer(raw,np.uint8).reshape(height,width,3)
            if reader.stdout.read(1) or reader.wait():
                raise ValueError('Raster clock did not terminate cleanly')
        finally:
            if reader.poll() is None:
                reader.kill()


def link_observation(row, pane, root, ordinal, identity):
    return {'id':f'{root}:{pane}:{ordinal}','channel':pane,'root':root,'source_frame_ids':identity,
            'measurement':row,'physical_identity':'unknown'}


def relations(source, runtime, archived, out, enabled, scale='scale'):
    sys.path[:0] = [str(runtime/'python'),str(archived/'benchmark'),str(archived),str(runtime/'vendor/P2_24')]
    from local_observation import correspond, fit
    from p1.core import Parameters, pair_metrics, quality
    cv2.setNumThreads(1)
    input_clock = read(out/'manifest.json')
    stream, clock = probe(source)
    assert [p['pts'] for p in clock] == [p['pts'] for p in input_clock['pool']]
    source_hash = digest(source)
    assert source_hash == input_clock['video_sha256']
    size = (320,max(8,round(320*stream['height']/stream['width'])))
    rasters = list(raster_stream(source,size,len(clock)))
    gray = [cv2.cvtColor(a,cv2.COLOR_BGR2GRAY) for a in rasters]
    points = [f'{source_hash}:{r["frame"]}:{r["pts"]}:{stream["time_base"]}' for r in clock]
    comparison = comparison_plan(clock,scale)
    by_pair = defaultdict(list)
    for name, pairs in comparison.items():
        for pair in pairs:
            by_pair[pair].append(name)
    phase = phase_adapter(pair_metrics,Parameters())
    reads = Counter()
    cache, items, e_rows = {}, [], defaultdict(list)
    for (i,j), modes in sorted(by_pair.items()):
        dt = clock[j]['seconds']-clock[i]['seconds']
        p,q = clock[i]['pts'],clock[j]['pts']
        roots = points[i],points[j]
        root = '|'.join(roots)+':cr02_correspondence'
        a,b,error,methods,counts = source_tracks(gray,i,j,cache,correspond,dt)
        move = np.linalg.norm(b-a,axis=1)
        active = len(move)>0 and np.count_nonzero(move>=1.65)>=3
        plain = describe_groups(a,b,error,methods,'spatial')
        coherent = describe_groups(a,b,error,methods,'coherent') if {'R3','R4'} & enabled else []
        rows = {'R1':relation_rows(plain,a,b,None,None,fit) if active else []}
        ref = {}
        if 'R3' in enabled:
            rows['R3'] = relation_rows(coherent,a,b,None,None,fit) if active else []
        if 'R4' in enabled:
            ref,hulls = reference_model(a,b,gray[i].shape,gray[i],gray[j],phase) if active else ({'status':'no_measured_motion'},None)
            rows['R4'] = relation_rows(coherent,a,b,ref,hulls,fit) if active else []
        relevant = {k for g in plain+coherent for k in g['points']}
        item = {'pts':[p,q],'frame_indices':[i,j],'root':root,'span_seconds':dt,'modes':modes,
                'source_frame_ids':roots,'correspondence':counts,
                'points':{str(k):[a[k].tolist(),b[k].tolist(),int(methods[k]),float(error[k])] for k in sorted(relevant)},
                'groups':{'spatial':plain,'coherent':coherent},'arms':rows,'reference':ref}
        if 'R0' in enabled and 'near' in modes:
            status,r0 = fit_point_support(gray[i],gray[j])
            item['R0'] = {'state':status,'measurements':r0,'root':'|'.join(roots)+':cr01_point_pair'}
            reads['R0_pair_attempts'] += 1
        if 'E' in enabled and ('near' in modes or 'long' in modes):
            observations = {k:list(item_observations(item,k)) for k in ('R3','R4') if k in rows}
            if combined := [o for arm in observations.values() for o in arm]:
                witness_pair(item,gray,combined)
                reads['E_tracking_pair_calls'] += 1
                reads['E_intermediate_raster_reuses'] += max(0,j-i-1)
                for k, arm in observations.items():
                    e_rows[k].extend(arm)
        items.append(item)
    evol = {k:build(rows) for k,rows in e_rows.items()}
    domains = []
    if 'spatial' in enabled:
        from stage12 import SpatialStudy, paired_endpoints
        windows = defaultdict(list)
        for i,r in enumerate(clock):
            windows[int(r['seconds']//30)].append({'pts':r['pts'],'source_frame':i,'t':r['seconds'],
                'time_base':stream['time_base'],'rgb':rasters[i],'gray':gray[i],'frame_id':points[i],
                'native_size':[stream['width'],stream['height']]} | quality(gray[i]))
        for fs in windows.values():
            study = SpatialStudy(fs)
            _, trace = paired_endpoints(fs,{'sha256':source_hash},measure=study)
            domains.extend(study.arms['C'])
            reads.update(study.operations)
            reads['spatial_comparison_pairs'] += len({tuple(row['pts']) for row in trace})
    proposal_rows = defaultdict(list)
    for item in items:
        for pane, rows in item['arms'].items():
            for k,row in enumerate(rows):
                route = link_observation(row,pane,item['root'],k,item['source_frame_ids'])
                route['pts'] = item['pts']
                for p in item['pts']:
                    proposal_rows[str(p)].append(route)
        for k,row in enumerate(item.get('R0',{}).get('measurements',[])):
            route = link_observation(row,'R0',item['R0']['root'],k,item['source_frame_ids'])
            route['pts'] = item['pts']
            for p in item['pts']:
                proposal_rows[str(p)].append(route)
    evolution_rows = []
    seen = set()
    revisions = {p['pts']:p for p in input_clock['pool']}
    for pane,result in evol.items():
        for row in result['chains']+result['extended']:
            key = (pane,tuple(row['pts']),tuple(row['roots']),tuple(row['keys']))
            if key in seen:
                continue
            seen.add(key)
            ident = sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest()
            evolution_rows.append({'id':ident,'channel':pane,'pts':row['pts'],'roots':row['roots'],'states':row['states'],
                 'shared_point_counts':row['shared_point_counts'],'scope':row['scope'],
                 'frame_ids':[revisions[p]['frame_id'] for p in row['pts']],
                 'catalogue_addresses':[p for p in row['pts'] if revisions[p]['in_catalog']]})
    domains_by_pts = defaultdict(list)
    for node in domains:
        domains_by_pts[str(node['measurement']['target_pts'])].append(node)
    write(out/'routes.json',{'schema':1,'source_sha256':source_hash,'time_base':stream['time_base'],
          'coordinate_scope':COORDINATE_SCOPE,'grid_size':size,'native_size':[stream['width'],stream['height']],
          'enabled':sorted(enabled),'per_pts':proposal_rows,'domains_by_pts':domains_by_pts,'evolution':evolution_rows})
    dump_gzip(out/'measurements.json.gz',{'source_sha256':source_hash,'time_base':stream['time_base'],'grid_size':size,
          'comparisons':items,'evolution':evol})
    write(out/'relations-receipt.json',{'source_sha256':source_hash,'time_base':stream['time_base'],
          'raster_count':len(rasters),'unique_comparison_roots':len(items),'plans':{k:len(v) for k,v in comparison.items()},
          'stage_counts':dict(reads),'rows':dict(Counter(k for z in items for k,v in z['arms'].items() for _ in v)
                                                  +Counter({'R0':sum(len(z.get('R0',{}).get('measurements',[])) for z in items)})),
          'spatial_records':len(domains),'evolution_records':len(evolution_rows)})


def run_case(task):
    name, source, runtime, archived, prior, out, enabled = task
    began = perf_counter()
    # Keep historical Stage 14 and CR/Stage 12 import precedence independently authenticated.
    cli = [sys.executable,'-B','-X','utf8',str(Path(__file__).resolve())]
    args = ['--source',str(source),'--runtime',str(runtime),'--archive',str(archived),'--output',str(out)]
    cmd = [*cli,'index',*args]
    if prior is not None:
        cmd += ['--historical-catalog',str(prior)]
    subprocess.run(cmd,check=True)
    subprocess.run([*cli,'relations',*args,'--disable',*[k for k in OPTIONS if k not in enabled]],check=True)
    write(out/'binding.json',{'version':1,'source_sha256':digest(source),
          'files':{name:digest(out/name) for name in PRODUCTS},
          'research_binding_sha256':digest(Path(__file__)),
          'seconds':perf_counter()-began})
    return name


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('run','index','relations'))
    for option in ('source','runtime','archive','output','cases','vault','historical-catalog','prior-density'):
        parser.add_argument('--'+option,type=Path)
    parser.add_argument('--disable',choices=OPTIONS,nargs='*',default=[])
    parser.add_argument('--select',nargs='+')
    parser.add_argument('--jobs',type=int,default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    enabled = set(OPTIONS)-set(args.disable)
    if args.mode == 'index':
        dense_index(args.source,args.runtime,args.archive,args.historical_catalog,args.output)
    elif args.mode == 'relations':
        relations(args.source,args.runtime,args.archive,args.output,enabled)
    else:
        cases = read(args.cases)['cases']
        assets = read(args.vault)['assets']
        args.output.mkdir(parents=True)
        tasks = []
        for row in cases:
            name = row['name']
            if args.select and name not in args.select:
                continue
            prior = next((p for p in args.prior_density.glob(f'*/{name}/C/catalog.json')),None) if args.prior_density else None
            tasks.append((name,source_file(row,assets),args.runtime,args.archive,prior,args.output/name,enabled))
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_case, task):task[0] for task in tasks}
            from concurrent.futures import as_completed
            failures = {}
            for job in as_completed(futures):
                name = futures[job]
                try:
                    print(job.result(),'complete',flush=True)
                except Exception as error:
                    failures[name] = str(error)
                    print(name,'failed',repr(error),flush=True)
            write(args.output/'run.json',{'complete':len(tasks)-len(failures),'failed':failures})
            raise SystemExit(bool(failures))
