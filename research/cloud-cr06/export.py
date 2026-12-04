"""Aggregate source-bound experiments and publish compact audit artifacts."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from analysis import ARMS, ATTRIBUTES
from reference import DIMS, CARRIERS, HERE, PINS, read, dump, digest

PAIRS=(('D1','D2'),('D2','D1'),('D1','D3'),('D3','D1'),('T','D2'),('D6','D2'),('union','D5'),('D4','D2'))
FORECASTS=('fixed','no_rank','historical','video','local')
MODES=('A_nominations','A_display_column','B_native','C_sparse')


def avg(x):
    return mean(x) if x else None


def table_counts(cells):
    sums={k:sum(x[k] for x in cells) for k in ('n','pass','fail','unknown')}
    n=sums['n']
    return sums|{'rate':sums['pass']/n if n else None,'interval':[
        sums['pass']/n,(sums['pass']+sums['unknown'])/n] if n else None}


def forecast_grade(rows):
    targets=[r for s in rows for r in s['forecasts'] if r['pool'] in CARRIERS and r['property']=='D2']
    common=[r for r in targets if all(r['estimates'].get(m) is not None for m in FORECASTS)]
    strict=[r for r in common if not r['root_overlap_pts']]
    out={'target_cells':len(targets),'common_cells':len(common),'strict_common_cells':len(strict),
         'presence_by_estimator':{m:sum(r['estimates'].get(m) is not None for r in targets) for m in FORECASTS}}
    grouped=defaultdict(list)
    for s in rows:
        for r in s['forecasts']:
            if r['pool'] in CARRIERS and r['property']=='D2' and all(r['estimates'].get(m) is not None for m in FORECASTS):
                grouped[s['case'],r['q']].append(r)
    for mode in FORECASTS:
        same=[]
        for group in grouped.values():
            for a,b in combinations(group,2):
                observed=a['actual_confirmed']-b['actual_confirmed']
                predicted=a['estimates'][mode]-b['estimates'][mode]
                if abs(observed)<1e-12:
                    continue
                same.append(.5 if abs(predicted)<1e-12 else float(observed*predicted>0))
        errors=lambda x: [abs(r['estimates'][mode]-r['actual_confirmed']) for r in x]
        dist=[]
        for r in common:
            lo,hi=r['actual_interval']
            pred=r['estimates'][mode]
            dist.append(max(0,lo-pred,pred-hi))
        out[mode]={'mae_confirmed':avg(errors(common)),'mae_no_shared_root':avg(errors(strict)),
                   'mean_distance_to_actual_interval':avg(dist),'rank_concordance':avg(same),'rank_pairs':len(same)}
    all_cross=[r for s in rows for r in s['forecasts'] if r['pool'] in CARRIERS and r['pool']!=r['property']]
    out['all_cross_properties_common_cells']=sum(all(r['estimates'].get(m) is not None for m in FORECASTS) for r in all_cross)
    out['all_cross_properties_common_mae']={m:avg([abs(r['estimates'][m]-r['actual_confirmed'])
        for r in all_cross if all(r['estimates'].get(k) is not None for k in FORECASTS)]) for m in FORECASTS}
    comp=[r for s in rows for r in s['forecasts'] if '_' in r['property']
          and r['estimates'].get('independence_assumption') is not None and r['estimates'].get('local') is not None]
    out['composite']={'cells':len(comp),'joint_mae':avg([abs(r['estimates']['local']-r['actual_confirmed']) for r in comp]),
                      'independence_mae':avg([abs(r['estimates']['independence_assumption']-r['actual_confirmed']) for r in comp])}
    return out


def summary(entries):
    rows=[v[0] for v in entries]
    measures=[v[1] for v in entries]
    count=len(rows)
    overview={m:{f'{a}->{b}':table_counts([r['matrix'][m][a][b] for r in rows if a in r['matrix'][m]])
                 for a,b in PAIRS} for m in MODES}
    compare=dict()
    for a,b in PAIRS:
        native_only,sparse_only,disagree=0,0,0
        for r in rows:
            if a not in r['matrix']['C_sparse']:
                continue
            n=r['matrix']['B_native'][a][b]
            sp=r['matrix']['C_sparse'][a][b]
            sn=set(n['passed_pts'])
            ss=set(sp['passed_pts'])
            native_only+=len(sn-ss)
            sparse_only+=len(ss-sn)
            disagree+=bool(sn^ss)
        compare[f'{a}->{b}']={'native_positive_only':native_only,'sparse_positive_only':sparse_only,'affected_clips':disagree}
    full_scope=Counter()
    for measure in measures:
        for window in measure['windows']:
            full_scope.update(window['operations'])
    sparse_ops=Counter()
    for measure in measures:
        known_ids=set()
        for scope in (list(measure['sparse'].values())+list(measure['recursive_sparse'].values())):
            for snap in scope['schedules']:
                key=snap['scope']['context_id']
                if key in known_ids:
                    continue
                sparse_ops.update(snap['operations'])
                known_ids.add(key)
    rows_d=[r for r in rows for d in r['range_recoveries'] if d['new']]
    ranges=[d for r in rows for d in r['range_recoveries']]
    dynamic={}
    for a,b in PAIRS:
        values=[r['matrix']['B_native'][a][b]['weight'] for r in rows if r['matrix']['B_native'][a][b]['n']]
        within=[max(ws)-min(ws) for r in rows if len(ws:=[q[b]['weight'] for q in r['matrix']['B_time_quarters'][a].values()
                    if q[b]['n']>=3])>=2]
        regional=[]
        for r in rows:
            halves=r['matrix']['B_space_halves'][a]
            if b in halves['0'] and all(h[b]['n'] for h in halves.values()):
                regional.append(abs(halves['0'][b]['weight']-halves['1'][b]['weight']))
        dynamic[a+'->'+b]={'video_min':min(values,default=None),'video_max':max(values,default=None),
                           'video_n':len(values),'median_time_range':median(within) if within else None,
                           'time_n':len(within),'median_spatial_range':median(regional) if regional else None}
    matched={}
    for mode in ARMS:
        xs=[r['matched'][mode] for r in rows]
        matched[mode]={'explicit_images':sum(v['actual_read_count'] for v in xs),
                       'native_pure_candidate_counts':sum(len(v['selection_pure']) for v in xs),
                       'target_pass':sum(v['cmp']['pass'] for v in xs),'target_unknown':sum(v['cmp']['unknown'] for v in xs),
                       'roles':sum(len(v['roles']) for v in xs),'ordered':sum(len(v['ordered']) for v in xs),
                       'unique_roles_retained':sum(len(v['unique_baseline_roles']) for v in xs),
                       'joint_pass':sum(v['joint_D1_D2'] for v in xs),'uniform_fills':sum(v['fallback_count'] for v in xs),
                       'scope_bound_reused_refs':sum(v['reused_predicate_roots'] for v in xs)}
    recursive={}
    for k in ('D1_D3','D3_D1'):
        xs=[r['recursive'][k] for r in rows]
        recursive[k]={'input':sum(v['steps'][0]['n'] for v in xs),
                       'first':sum(v['steps'][0]['pass'] for v in xs),'native_second':sum(v['steps'][1]['pass'] for v in xs),
                       'sparse_second':sum(v['sparse_second']['pass'] for v in xs),
                       'Sparse_unknown_second':sum(v['sparse_second']['unknown'] for v in xs),
                       'first_roles':sum(len(v['roles_after_first']) for v in xs),
                       'native_second_roles':sum(len(v['native_roles']) for v in xs),
                       'sparse_second_roles':sum(len(v['sparse_roles']) for v in xs),
                       'lost_original_roles':sum(len(v['lost_original_roles']) for v in xs)}
    preexisting=set()
    for r,base,_ in entries:
        for d in r['range_recoveries']:
            preexisting.update((r['case'],d['property'],p) for p in d['new'] if p not in base['pools']['union'])
    return {'cases':count,'native_addresses':sum(len(r['clock']) for r in rows),
            'frozen_catalogue_regression_clips':sum(r['archive_comparison_checked'] for r in rows),
            'roles_in_test_inventory':sum(len(r['truth_opportunities']['eligible_test_pool']['roles']) for r in rows),
            'groups_in_test_inventory':sum(len(r['truth_opportunities']['eligible_test_pool']['ordered']) for r in rows),
            'cross_matrix':overview,'native_sparse_diff':compare,'dynamic_scope_variation':dynamic,
            'diagonal_observed':{d:{'nonempty':sum(bool(r['matrix']['B_native'][d][d]['n']) for r in rows),
                                   'observed':table_counts([r['matrix']['B_native'][d][d] for r in rows])} for d in DIMS},
            'forecasts':forecast_grade(rows),'matched':matched,'recursive':recursive,
            'sparse_order_effect_clips':sum(r['recursive']['D1_D3']['sparse_second']['passed_pts'] !=
                                      r['recursive']['D3_D1']['sparse_second']['passed_pts'] for r in rows),
            'scoped':{'ranges':len(ranges),'new_address_occurrences':sum(len(d['new']) for d in ranges),
                      'new_source_property_keys':len({(r['case'],d['property'],p) for r,d0,_ in entries
                                                     for d in r['range_recoveries'] for p in d['new']}),
                      'novel_outside_full_original_union':len(preexisting),'cases_with_recovered':len({r['case'] for r in rows_d}),
                      'reused_context_roots':sum(d['cost']['reused_context_roots'] for d in ranges)},
            'predicates':{m:{'images':sum(len(r['predicates'][m]['selected']) for r in rows),
                              'roles':sum(len(r['predicates'][m]['roles']) for r in rows),
                              'ordered':sum(len(r['predicates'][m]['ordered']) for r in rows),
                              'joint_pass':sum(r['predicates'][m]['AND']['pass'] for r in rows)}
                          for m in rows[0]['predicates']},
            'native_kernel_operations':dict(full_scope),'sparse_kernel_operations_by_distinct_context':dict(sparse_ops),
            'whole_case_measured_wall_total_seconds':sum(r['cold_wall_seconds'] for r in rows),
            'full_pool_time_and_nominations_unchanged':True}



def combined_forms(doc):
    out={}
    for v in doc['tasks']:
        for mode,d in v['results'].items():
            if mode not in out:
                out[mode]=Counter()
            out[mode].update({k:d[k] for k in ('qualified_kept','qualified_total','unqualified','fields',
                                                 'displayed_tool_or_prototype_count','bytes','basic_attributes')})
    return {m:dict(v) for m,v in out.items()}


def scrub(value, roots):
    if isinstance(value,str):
        for i,p in enumerate(roots):
            value=value.replace(p,f'<scratch-{i}>')
        return value
    if isinstance(value,list):
        return [scrub(row,roots) for row in value]
    if isinstance(value,dict):
        return {k:scrub(v,roots) for k,v in value.items()}
    return value


def main(work,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted((work/'scored').glob('*.json.gz')):
        row=read(path)
        measure=read(work/'measurements'/path.name)
        original=read(work/'originals'/path.name)
        assert row['sha256']==measure['sha256']==original['sha256']
        rows.append((row,measure,original))
    assert len(rows)==41
    assert Counter(r['cohort'] for r,_,_ in rows)=={'exposed':35,'holdout':6}
    # Compact results retain every point and compute reference; engine logs regenerate from the recipe.
    records={}
    witnesses=[]
    for row,measure,origs in rows:
        case=row['case']
        ranges=[]
        for r in row['range_recoveries']:
            ranges.append(r|{'outside_full_original_catalogue':sorted(set(r['new'])-set(measure['pools']['union']))})
        scored=row|{'range_recoveries':ranges}
        scored.pop('matrix')
        scored.pop('forecasts')
        dump(out/'rows'/f'{case}.json.gz',{'scores':scored,'origins':measure,'delivery':origs})
        dump(out/'matrix'/f'{case}.json.gz',row['matrix'])
        dump(out/'forecasts'/f'{case}.json.gz',row['forecasts'])
        for p,d in origs['explicit_native_originals'].items():
            if 'witness' not in d:
                continue
            file=d['witness']['file']
            new=(out/file)
            new.parent.mkdir(parents=True,exist_ok=True)
            new.write_bytes((work/file).read_bytes())
            witnesses.append({**d['witness'],'case':case,'source_sha256':row['sha256'],
                              'pts':int(p),'time_base':row['time_base'],'rgb_sha256':d['pixel_sha256'],
                              'png_sha256':d['png_sha256']})
        records[case]={'sha256':row['sha256'],'cohort':row['cohort'],'time_base':row['time_base'],
                       'native_frames':len(row['clock']),'matrix':f'matrix/{case}.json.gz',
                       'measurements_and_delivery':f'rows/{case}.json.gz','forecast':f'forecasts/{case}.json.gz'}
    dump(out/'sources.json',records)
    dump(out/'witnesses'/'index.json',witnesses)
    with (out/'counts.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(('case','cohort','mode','candidate_pool','attribute','theoretical_B','n','pass','fail','unknown','weight'))
        for row,_,_ in rows:
            for mode in MODES:
                for pool,vals in row['matrix'][mode].items():
                    for d,value in vals.items():
                        writer.writerow((row['case'],row['cohort'],mode,pool,d,*[value[k] for k in ('B','n','pass','fail','unknown','weight')]))
    for suffix in ('full-duration-exploratory.json.gz','recursive-order-exploratory.json.gz','supplement-summary.json'):
        dump(out/suffix,read(work/suffix))
    forms=read(work/'forms.json')
    dump(out/'forms.json',forms)
    host=read(work/'host/result.json')
    dump(out/'host-check.json',scrub(host,[str(work),str(work.parent)]))
    dump(out/'holdout-rubrics.json.gz',{p.stem:read(p) for p in (work/'new/rubric').glob('*.json')})
    counts={c:summary([x for x in rows if x[0]['cohort']==c]) for c in ('exposed','holdout')}
    dump(out/'summary.json',{'counts':counts,'forms':combined_forms(forms),
                             'actual_native_pngs_prepared':sum(len(o['explicit_native_originals']) for _,_,o in rows),
                             'actual_unique_matched_native_reads':sum(o['unique_matched_addresses'] for _,_,o in rows),
                             'official_host_cases':len(host),'witness_count':len(witnesses),'pins':PINS})
    print(len(rows),'case exports,',len(witnesses),'direct decoded original witnesses')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('work',type=Path)
    cli.add_argument('out',type=Path)
    a=cli.parse_args()
    main(a.work.resolve(),a.out.resolve())
