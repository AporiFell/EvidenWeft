"""Portable reports data and independently checkable CR-05 receipts."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
from pathlib import Path

from PIL import Image

from replay import HERE, read, dump, DIMS


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def totals(items):
    return {'addresses':sum(x['n'] for x in items),'roles':sum(len(x['roles']) for x in items),
            'ordered':sum(len(x['ordered']) for x in items),
            'outside':sum(x['outside'] for x in items),
            'slot_repeats':sum(x['additional_addresses_same_role'] for x in items),
            'pixel_repeats':sum(x.get('pixel_repeat',0) for x in items)}


def historical(rows):
    result={}
    for kind in ('prefix','request_prefix'):
        budgets=sorted({int(n) for r in rows for n in r[kind]})
        result[kind]={n:{'clips':len(replicates),'modes':{m:totals([v[m] for v in replicates]) for m in DIMS}}
                     for n in budgets if (replicates:=[r[kind][str(n)] for r in rows if str(n) in r[kind]])}
    result['natural']={m:totals([r['natural'][m] for r in rows]) |
        {'metadata_calls':sum(r['metadata_counts'][m] for r in rows)} for m in DIMS}
    return result


def summaries(rows):
    exemplar=rows[0]
    org={}
    for arm in exemplar['organization']:
        org[arm]={}
        for k in ('4','8','12'):
            common=[r for r in rows if all(k in d for d in r['organization'].values())]
            org[arm][k]={'cases':len(common),**totals([r['organization'][arm][k] for r in common])}
    evol={}
    for arm in exemplar['evolution']:
        items=[r['evolution'][arm] for r in rows]
        states=Counter()
        for x in items:
            states.update(x['strict_states'])
        evol[arm]={'matched':totals([x['matched'] for x in items]),'pure':totals([x['candidate_only'] for x in items]),
                   'strict_states':dict(states),'routes_inspected':sum(len(x['rows']) for x in items),
                   'outside_catalogue_addresses':sum(x['outside_catalogue_addresses'] for x in items)}
    follow={}
    for arm in exemplar['follow']:
        entries=[r['follow'][arm] for r in rows]
        follow[arm]={'with_anchor':totals([x['matched'] for x in entries]),
            'pure_with_anchor':totals([x['pure'] for x in entries]),
            'new_roles':sum(len(x['new_roles']) for x in entries),
            'pure_new_roles':sum(len(x['pure_new_roles']) for x in entries),
            'pure_address_count':sum(x['pure_address_count'] for x in entries),
            'no_pure_matches':sum(x['pure_address_count']==0 for x in entries)}
    scope={}
    names=sorted({k for r in rows for k in r['scopes'] if k!='amr'})
    for name in names:
        tracks=[r['scopes'][name] for r in rows if name in r['scopes']]
        scope[name]={'cases':len(tracks),'event_roles':sum(len(t['event_roles']) for t in tracks),
                     'any_event_cases':sum(bool(t['event_roles']) for t in tracks),
                     'any_spatial_target_evidence':sum(t['target_tile_affine_hits']>0 for t in tracks),
                     'address_window_size':sum(t['known_pt_count'] for t in tracks)}
    amr=[r['scopes']['amr'] for r in rows if 'amr' in r['scopes']]
    return {'cases':len(rows),'available_roles':sum(len(r['roles']) for r in rows),
            'available_ordered':sum(len(r['combinations']) for r in rows),
            'matched':{m:totals([r['matched'][m] for r in rows]) |
                       {'sources_allowing_independently_tested_non_catalogue_access':sum(
                        r['matched'][m]['outside_catalogue_access_verified'] for r in rows)} for m in DIMS},
            'organization':org,'evolution':evol,'follow':follow,'scope':scope,
            'scope_union_cases_with_event':sum(any(x.get('event_roles') for x in r['scopes'].values()) for r in rows),
            'amr':{'cases':len(amr),'actual_direct':totals([x['direct'] for x in amr]),
                   'actual_refined':totals([x['refined_originals'] for x in amr]),
                   'time_refs':sum(x['time_calculations'] for x in amr),'space_refs':sum(x['space_calculations'] for x in amr),
                   'auto_attachments':sum(x['metadata_attachments'] for x in amr)},
            'pool_pixel_repeats':sum(r['pool_pixel_repeat'] for r in rows),
            'catalogue_pixel_repeats':sum(r['catalogue_pixel_repeat'] for r in rows),
            'reason_stats':{k:sum(r['reasons'][k] for r in rows) for k in exemplar['reasons']},
            'verified_delivery_addresses':sum(r['verified_delivered_native_count'] for r in rows)}


def scrub(value, roots):
    if isinstance(value,str):
        for i,root in enumerate(roots):
            value=value.replace(str(root),f'<scratch-{i}>')
        return value
    if isinstance(value,list):
        return [scrub(x,roots) for x in value]
    if isinstance(value,dict):
        return {k:scrub(v,roots) for k,v in value.items()}
    return value


def curve_file(out, past, rows):
    with (out/'coverage.csv').open('w',newline='',encoding='utf8') as f:
        csvfile=csv.writer(f,lineterminator='\n')
        csvfile.writerow(('case','cohort','study','mode','n','roles','ordered','outside','repeat_pixels'))
        def line(case, cohort, study, key, v):
            csvfile.writerow((case,cohort,study,key,v['n'],len(v['roles']),len(v['ordered']),v['outside'],
                              v.get('pixel_repeat','')))
        for r in past:
            for budget in r['prefix'].values():
                for mode,v in budget.items():
                    line(r['case'],'exposed','historical_prefix',mode,v)
        for r in rows:
            for key,v in r['matched'].items():
                line(r['case'],r['cohort'],'matched_runtime',key,v)
            for key,curve in r['organization'].items():
                for v in curve.values():
                    line(r['case'],r['cohort'],'organization',key,v)
            for key,v in r['follow'].items():
                line(r['case'],r['cohort'],'anchor_follow',key,v['matched'])
            for key,v in r['evolution'].items():
                line(r['case'],r['cohort'],'evolution',key,v['matched'])


FACTS = {
    'simple-static': ('The synthetic layout is unchanged in the recorded interval.',
                      'Multiple timestamped PNGs can have identical pixels.'),
    'repeated': ('The orange and cyan textures exhibit different relations across episodes.',
                 'A background or third-layer route can point to a useful original without measuring that pair.'),
    'micro': ('The small yellow region shifts briefly while larger unrelated changes occur.',
              'A valid automated bracket may correspond to the distractor.'),
    'handover-a': ('Middle images contain two different relative layouts, with independent orange motion first.',
                   'The paired clip has the same first and last pixels, but different first-excursion relative motion.'),
    'handover-b': ('The earlier excursion also moves cyan, producing a different visible relative layout.',
                   'The paired clip has the same first and last pixels.'),
    'emergence': ('Covered pixels disappear from the image for part of the source.',
                  'The path and identity behind the opaque reference remain unknown.'),
    'crossed-pulses': ('A brief small-region excursion and a persistent larger response occur at different times.',
                       'The endpoint of one response does not establish the other.'),
}


def protocols(out, rows, tasks):
    def count(x):
        return len(x['roles'])
    visible = [r for r in rows if count(r['matched']['B']) > count(r['matched']['A'])]
    ranking = [r for r in rows if r['organization']['temporal_ranges'].get('8') and
               count(r['organization']['temporal_ranges']['8'])>count(r['organization']['time']['8'])]
    links = [r for r in rows if len(r['follow']['combined']['new_roles'])>len(r['follow']['time']['new_roles'])]
    evolution = sorted((r for r in rows if count(r['evolution']['query_ranges']['matched'])>
                        count(r['evolution']['host_first']['matched'])),
                       key=lambda r:r['cohort']!='holdout')
    by_name={r['case']:r for r in rows}
    options={'addresses_vs_reasons':visible, 'optional_ordering':ranking, 'anchor_relationships':links,
             'evolution_views':evolution, 'disclosure':['cr04-d-micro'], 'low_burden_control':['cr04-d-simple-static'],
             'identical_boundary_pair':['cr05-h-handover-a','cr05-h-handover-b'],
             'unknown_occlusion':['cr05-h-emergence']}
    public, rubrics = {}, {}
    for factor,candidates in options.items():
        group = [by_name[k] for k in candidates] if candidates and isinstance(candidates[0],str) else candidates[:1]
        for r in group:
            case = r['case']
            key = f'CR05-T{len(public)+1:02d}'
            public[key]={'question':tasks[case]['question'],'source_sha256':r['sha256'],'frozen_factor':factor,
                         'source_authority':'same assigned source, all legal native PTS, same native image quality'}
            facts,alternative=FACTS.get(case[7:],(
                'Verify the original image at each marked observation phase and compare the ordered phases.',
                'Matching or missing observations do not establish identity or a continuous event.'))
            rubrics[key]={'case':case,'source_sha256':r['sha256'],'rubric_sha256':r['rubric_sha256'],
                          'positions_to_review':r['roles'],'strictly_ordered':r['combinations'],
                          'facts':facts,'competing_or_unknown':alternative,
                          'claims_requiring_review':['spatial referent matches the claim','separate visible states and unknown intervals',
                                                     'verify alternate explanations against native originals']}
    dump(out/'future-agent-tasks.json',{'models_run':0,'tasks':public,
        'procedure':'Use one paired change at a time. Present only the natural question and opaque authorized source alias.',
        'conditions': {'addresses_vs_reasons':'Same catalogue A/B, common exact source, expose only nomination reasons',
                       'optional_ordering':'Same catalogue and tools, original ordering versus optional time-partition view',
                       'anchor_relationships':'Same existing native anchor, ordinary temporal follow-up versus optional measured links',
                       'evolution_views':'Same measured E inventory and native access, host first page versus independent time-range view',
                       'disclosure':'Same D tools after disclosure, static versus dynamic with static fallback',
                       'low_burden_control':'Allow independent native time/address navigation',
                       'identical_boundary_pair':'Evaluate paired sources in separate randomized sessions',
                       'unknown_occlusion':'Grade observability from exact images and explicitly retained unknowns'}})
    dump(out/'future-agent-rubrics.json',{'public_sha256':digest(out/'future-agent-tasks.json'),'rubrics':rubrics})


def contextual_witness(out, live, rows):
    reviews = HERE.parent/'cloud-cr04'/'results'/'matrix'
    for r in rows:
        case=r['case']
        review=reviews/f'{case}-chain-review.json.gz'
        if not review.exists():
            continue
        verdicts=read(review)
        query=read(live/case/'result.json.gz')
        order=query['evolution']['distributed']
        for route in order['ids']:
            verdict=verdicts[route]
            possible=set(order['images']).intersection(verdict['slot_pts'])
            if not possible or verdict['verification']!='verified_transition' or verdict['target_anchor']:
                continue
            pts=min(possible)
            index=r['source_clock'].index(pts)
            frame=live/case/'source-native'/r['sha256']/f'frame_{index}.png'
            output=out/'witnesses'/case/f'{pts}.png'
            output.parent.mkdir(parents=True,exist_ok=True)
            with Image.open(frame) as media:
                digest_rgb=sha256(media.tobytes()).hexdigest()
                media.save(output,optimize=True)
            doc={'case':case,'pts':pts,'time_base':query['time_base'],'source_sha256':r['sha256'],
                 'native_rgb_sha256':digest_rgb,'png_sha256':digest(output),'file':str(output.relative_to(out)),
                 'selection':'verified_relative_path_on_other_layers','roles':[k for k,v in r['roles'].items() if pts in v]}
            dump(out/'verified-context-witness.json',{'native_witness':doc,'runtime_receipt':query['native'][str(pts)],
                                                    'sequence_id':route,'review':verdict})
            return doc
    return None


def export(args):
    rows=sorted((read(p) for p in (args.out/'scores').glob('*.json.gz')),key=lambda r:r['case'])
    assert len(rows)==31
    past=read(args.replay)
    sources=[(args.history,args.live,'development'),(args.history,args.live,'holdout'),
             (args.fresh,args.fresh_query,'holdout')]
    tasks, roots, locked_rubrics = {}, [args.live.parent,args.history,args.fresh], {}
    query_costs = {}
    for root,query,split in sources:
        for task in read(root/f'{split}-tasks.json'):
            case=task['case']
            tasks[case]=task
            locked_rubrics[case]=read(root/'rubric'/f'{case}.json')
            files={'queries':query/case/'result.json.gz','scopes':query/case/'scopes.json.gz',
                   'binding':root/'bundle'/case/'binding.json',
                   'relation_receipt':root/'bundle'/case/'relations-receipt.json'}
            query_data=read(files['queries'])
            query_costs[case]={m:{'rank_calls':sum(x['attachments']==0 and x['tool'] not in ('video_open','observation_goal')
                                                       for x in arm['calls']),
                                   'rank_output_bytes':sum(x['rendered_bytes'] for x in arm['calls']
                                                           if x['attachments']==0 and x['tool'] not in ('video_open','observation_goal')),
                                   'explicit_images_scored':len(arm['native']),
                                   'explicit_images_access_check':len(arm['accessCheck'])}
                               for m,arm in query_data['matched'].items()}
            dump(args.out/'receipts'/f'{case}.json.gz',{'original_hashes':{k:digest(f) for k,f in files.items()},
                   'receipts':scrub({k:read(f) for k,f in files.items()},roots)})
    dump(args.out/'runtime-query-costs.json',query_costs)
    dump(args.out/'historical-replay.json.gz',past)
    dump(args.out/'scores.json.gz',rows)
    frame_index = {x['file']:x for r in rows for x in r['witnesses']}
    context = contextual_witness(args.out,args.live,[r for r in rows if r['cohort']=='exposed'])
    if context:
        frame_index[context['file']]=context
    dump(args.out/'witnesses'/'index.json',list(frame_index.values()))
    dump(args.out/'summary.json',{'historical':historical(past),'current':{cohort:summaries(
        [r for r in rows if r['cohort']==cohort]) for cohort in ('exposed','holdout')}})
    dump(args.out/'holdout-source-and-rubric.json.gz',{case:{'task':scrub(tasks[case],roots),'rubric':rubric}
                        for case,rubric in locked_rubrics.items() if case.startswith('cr05-')})
    dump(args.out/'holdout-counterfactual.json',read(args.fresh/'counterfactual-cr05.json'))
    protocols(args.out,rows,tasks)
    curve_file(args.out,past,rows)
    checks = {'runtime_environment':read(args.fresh/'environment.json'),
              'cr05_pins':read(Path(__file__).with_name('method.json'))['versions'],
              'holdout_dense_run':read(args.fresh/'run-holdout-C.json'),
              'holdout_query_run':read(args.fresh_query/'run-holdout.json'),
              'exposed_development_query_run':read(args.live/'run-development.json'),
              'exposed_historical_holdout_query_run':read(args.live/'run-holdout.json'),
              'historical_private_regression':'unavailable',
              'models_run':0}
    for name,path in [('capability_runtime',args.live.parent/'capability-check'/'result.json'),
                      ('cold_and_warm_native_parity',args.live.parent/'cold-warm-parity.json')]:
        if path.exists():
            checks[name]=read(path)
    dump(args.out/'regression.json',checks)
    print(len(rows),'scored sources, actual query and scope receipts exported',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for p in ('history','live','fresh','fresh_query','replay','out'):
        cli.add_argument(p,type=Path)
    export(cli.parse_args())
