"""Write compact, path-free research ledgers and aggregate paired outcomes."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median

import numpy as np

from fixtures import legacy
from review import difference, project
from runner import read, read_gzip, dump_gzip, digest


COHORTS={
    'inherited-review':'near','inherited-independent':'near','inherited-frozen':'near',
    'inherited-smoke':'scale','new-development':'scale','new-holdout':'scale',
}
USEFUL={'correct_target','correct_other'}


def fold_cases(items):
    measures={}
    modes={k for _,c in items for k in c['summary'] if k not in ('R0','M0')}
    for mode in sorted(modes):
        arm_rows=defaultdict(list)
        for _,c in items:
            for arm,row in c['summary'].get(mode,{}).items():
                arm_rows[arm].append(row)
        measures[mode]={}
        for arm,rows in arm_rows.items():
            merged={'clips':len(rows)}
            for key in ('outputs','comparisons','output_comparisons','actual_target_eligible',
                        'strict_old_target_pairs','scoped_nonredundant_pairs','distinct_output_pts'):
                merged[key]=sum(r[key] for r in rows)
            for key in ('verdict','preservation','relation_kinds','reference_status'):
                outcomes=Counter()
                for r in rows:
                    outcomes.update(r[key])
                merged[key]=dict(outcomes)
            merged['elapsed_span_extrema_seconds']=[
                min(r['span_min_max'][0] for r in rows),max(r['span_min_max'][1] for r in rows)]
            measures[mode][arm]=merged
    r0=[c['summary']['R0'] for _,c in items if 'R0' in c['summary']]
    if r0:
        verdict=Counter()
        for r in r0:
            verdict.update(r['verdict'])
        measures['R0']={k:sum(r[k] for r in r0) for k in
                        ('comparisons','outputs','actual_target_eligible','strict_old_target_pairs')}
        measures['R0']|={'clips':len(r0),'verdict':dict(verdict)}
    m0=[c['summary']['M0'] for _,c in items if 'M0' in c['summary']]
    if m0:
        kinds=Counter()
        states=Counter()
        for r in m0:
            kinds.update(r['kind_counts'])
            states.update(r['trace_states'])
        measures['M0']={'clips':len(m0),'D3_addresses_total':sum(len(r['D3_pts']) for r in m0),
                        'kind_counts':dict(kinds),'trace_states':dict(states)}
    return measures


def common_pairs(items):
    counts=Counter()
    for _, case in items:
        old={tuple(r['pts']):r for r in case['legacy'].get('R0',[])}
        for row in case['comparisons']:
            previous=old.get(tuple(row['pts']))
            if previous is None or 'near' not in row['modes']:
                continue
            counts['same_source_pts_comparisons']+=1
            if not previous['expected_target_changed']:
                continue
            counts['cr01_target_eligible']+=1
            counts['R0_strict']+=any(x['strict_cr01_target'] for x in previous['relations'])
            for arm, observations in row['relations'].items():
                counts[f'{arm}_strict']+=any(x['strict_cr01_target'] for x in observations)
    return dict(counts)


def compact_comparison(c):
    records=[]
    records0=[]
    for item in c['comparisons']:
        verdict={}
        for arm in ('R1','R3','R4'):
            answers=item['relations'][arm]
            verdict[arm]={'verdict':dict(Counter(x['verdict'] for x in answers)),
                          'kinds':dict(Counter(x['relation'] for x in answers)),
                          'target':any(x['strict_cr01_target'] for x in answers)}
        records.append({'pts':item['pts'],'frame_indices':item['frame_indices'],'modes':item['modes'],
                        'span_seconds':item['span_seconds'],'groups':item['group_counts'],'matches':item['correspondence'],
                        'state':item['state'],'eligible':item['expected_target_changed'],'arms':verdict,
                        'R2_equals_R1':item['R2_equivalence_px']==0.0,
                        'reference':item.get('chosen_reference',item['reference_state'])})
    for item in c['legacy'].get('R0',[]):
        verdict=Counter(x['verdict'] for x in item['relations'])
        records0.append({'pts':item['pts'],'eligible':item['expected_target_changed'],'state':item['state'],
                         'verdict':dict(verdict),'target':any(x['strict_cr01_target'] for x in item['relations'])})
    return {'case':c['case'],'asset_id':c['asset_id'],'time_base':c['time_base'],'comparisons':records,
            'R0':records0,'M0':c['legacy'].get('M0')}


def same_domain_references(root,name,profile,truth):
    if 'affines' not in truth['frames'][0]:
        return []
    raw=read_gzip(root/'runs'/profile/name/'comparison.json.gz')
    answer=[]
    labels={x['pts']:x for x in truth['frames']}
    for r in raw['comparisons']:
        if 'near' not in r['modes']:
            continue
        ref=r['reference']
        phase=ref.get('phase_translation') or {}
        chosen=ref.get('chosen')
        if not (phase.get('registration_valid') and chosen):
            continue
        p,q=r['pts']
        real=difference(labels[p]['affines'][0],labels[q]['affines'][0])
        points=np.asarray(chosen['before_hull'])
        expected=project(real,points)
        heldout_model=float(np.median(np.linalg.norm(project(np.asarray(chosen['matrix']),points)-expected,axis=1)))
        historical_phase=float(np.median(np.linalg.norm(points+[phase['dx'],phase['dy']]-expected,axis=1)))
        answer.append({'pts':r['pts'],'heldout_model_px':heldout_model,'phase_translation_px':historical_phase,
                       'model':chosen['name'],'heldout_hull_points':len(points)})
    return answer


def chain_validation(c,relations):
    by_pair={tuple(r['pts']):r for r in c['comparisons']}
    out=[]
    for row in relations:
        a,b,d=row['pts']
        relevant=[next((x for x in by_pair[k]['relations']['R4'] if x['groups']==g and x['relation']==s),None)
                  for k,g,s in zip(((a,b),(b,d)),row['groups'],row['states'],strict=True)]
        if any(x is None or x['verdict'] not in USEFUL for x in relevant):
            continue
        if relevant[0]['layers']==relevant[1]['layers']:
            out.append({'pts':row['pts'],'states':row['states'],'layers':relevant[0]['layers'],
                        'source_roots':row['comparison_roots'],
                        'shared_endpoint_matched_points':row['shared_endpoint_matched_points']})
    return out


def output(root,out):
    out.mkdir(parents=True,exist_ok=True)
    environment=read(root/'environment.json')
    metadata={'environment':environment,'cohorts':{},'cr01_fixed_replay':{},'engineering':{}}
    compact={}
    individual=[]
    nom=[]
    geometry_records=[]
    completed=set()
    for suite,profile in COHORTS.items():
        document=root/'data'/f'{suite}.json'
        if not document.is_file():
            metadata['cohorts'][suite]={'status':'unrun'}
            continue
        names=read(document)
        evidence=root/f'evidence-{suite}-{profile}.json'
        consumers={r['case']:r for r in read(evidence)} if evidence.is_file() else {}
        readings=[]
        by_scene=defaultdict(list)
        paired_refs=defaultdict(list)
        cost_rows=[]
        chains=[]
        for case in names:
            folder=root/'runs'/profile/case
            observed=root/'review'/profile/f'{case}.json.gz'
            if not (folder/'done.json').is_file() or not observed.is_file():
                continue
            graded=read_gzip(observed)
            truth=read(root/'data/rubric'/f'{case}.json')
            scene=truth['spec']['scene']
            if truth['asset_id']!=graded['asset_id']:
                raise ValueError(f'Source changed: {case}')
            checkpoint=read(folder/'done.json')
            readings.append((case,graded))
            by_scene[scene].append((case,graded))
            cost_rows.append(checkpoint)
            key=(profile,case)
            if key not in completed:
                compact[profile,case]=compact_comparison(graded)
                geometry=same_domain_references(root,case,profile,truth)
                if geometry:
                    geometry_records.append({'case':case,'scene':scene,'profile':profile,'comparisons':geometry})
                completed.add(key)
                max_delta=max((r['R2_equivalence_px'] for r in graded['comparisons']),default=0.)
                for mode in ('5fps','10fps','adjacent','near','long','multi'):
                    for arm,row in graded['summary'].get(mode,{}).items():
                        individual.append({'case':case,'scene':scene,'partition':graded['suite_label'],'sha256':truth['sha256'],
                                           'profile':profile,'scale':mode,'arm':arm,'comparisons':row['comparisons'],
                                           'outputs':row['outputs'],'output_comparisons':row['output_comparisons'],
                                           'distinct_output_pts':row['distinct_output_pts'],
                                           'scoped_nonredundant_pairs':row['scoped_nonredundant_pairs'],
                                           'strict_old_target_pairs':row['strict_old_target_pairs'],
                                           'actual_target_eligible':row['actual_target_eligible'],
                                           'center_error_px':max_delta,'run_seconds':round(checkpoint['seconds'],3),
                                           'peak_rss_bytes':checkpoint['peak_rss_bytes'],'record_bytes':checkpoint['bytes'],
                                           **row['verdict']})
            for raw in geometry_records:
                if raw['case']==case and raw['profile']==profile:
                    paired_refs[scene].extend(raw['comparisons'])
            if case in consumers:
                use=consumers[case]
                verified=chain_validation(graded,use['linked_changes'])
                chains.append({'case':case,'candidate_switches':len(use['linked_changes']),'verified_switches':len(verified),
                               'example':verified[0] if verified else None})
                nom.append({'suite':suite,'case':case,'linked_change_count':len(use['linked_changes']),
                            'verified_change_count':len(verified),'natural_catalog':use['natural_catalog'],
                            **{k:r for k,r in use.items() if k in ('projection_contract','figure_contract')}})
        def reference_counts(rows):
            return {'paired':len(rows),
                    'median_heldout_model_px':median(r['heldout_model_px'] for r in rows),
                    'median_phase_translation_px':median(r['phase_translation_px'] for r in rows),
                    'references_over_2px':sum(r['heldout_model_px']>2 for r in rows)} if rows else {'paired':0}
        cohort={'expected_clips':len(names),'reviewed_clips':len(readings),'unreviewed':sorted(set(names)-{x for x,_ in readings}),
                'comparison_receipts':sum(c['actual_unique_comparisons'] for c in cost_rows),
                'wall_seconds_sum':round(sum(c['seconds'] for c in cost_rows),2),
                'peak_rss_bytes':max((c['peak_rss_bytes'] for c in cost_rows),default=0),
                'raw_bytes':sum(c['bytes'] for c in cost_rows),
                'measurement':fold_cases(readings),'common_R0_R4_near_pairs':common_pairs(readings),'by_scene':{s:fold_cases(rows) for s,rows in by_scene.items()},
                'paired_reference_vs_phase':{s:reference_counts(rows) for s,rows in paired_refs.items()},
                'transitions':chains}
        metadata['cohorts'][suite]=cohort
    for j in (root/'amr').glob('*/report.json'):
        metadata['engineering'][j.parent.name]=read(j)
    replay=root/'baseline-replay.json'
    if replay.is_file():
        metadata['cr01_fixed_replay']=read(replay)
    for name in ('independence-regression.json','metamorphic-regression.json'):
        report=root/name
        if report.is_file():
            legacy.save(out/name,read(report))
    aliases=defaultdict(set)
    for record in compact.values():
        aliases[record['asset_id']].add(record['case'])
    metadata['source_identity']={
        'cases':len({case for _,case in compact}), 'distinct_source_hashes':len(aliases),
        'shared_source_aliases':{asset:sorted(cases) for asset,cases in aliases.items() if len(cases)>1},
    }
    legacy.save(out/'summary.json',metadata)
    dump_gzip(out/'comparisons.json.gz',[{'profile':k[0]}|r for k,r in sorted(compact.items())])
    dump_gzip(out/'nomination-usage.json.gz',nom)
    dump_gzip(out/'reference-errors.json.gz',geometry_records)
    if individual:
        columns=list(dict.fromkeys(k for row in individual for k in row))
        with (out/'per-video.csv').open('w',encoding='utf8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
            writer.writeheader()
            writer.writerows(individual)
    print({k:v.get('reviewed_clips',0) for k,v in metadata['cohorts'].items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    output(args.root.resolve(),args.output.resolve())
