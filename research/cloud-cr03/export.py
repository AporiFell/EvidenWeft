"""Export compact intermediate and final ledgers without transient paths."""
import argparse
from collections import Counter,defaultdict
import csv
from pathlib import Path
from statistics import median

from media import legacy
from runner import dump_gzip,read,read_gzip
from experiment import iter_suite

SUITES=('near','scale','development','holdout')


def add_counter(a,b,keys):
    for key in keys:
        target=a.setdefault(key,Counter())
        target.update(b.get(key,{}))


def fold(rows):
    result={'cases':len(rows),'comparison_rows':0,'matched_core_pairs':0,'domain_counts':Counter(),
            'near_arms':{},'overlap':{'5':Counter(),'9':Counter()},
            'evolution':{},'E0':Counter(),'per_case':{}}
    for case in rows:
        result['comparison_rows']+=len(case['comparisons'])
        result['domain_counts'].update(case['domain_counts'])
        for record in case['comparisons']:
            if 'near' in record['modes']:
                for arm,r in record['arms'].items():
                    target=result['near_arms'].setdefault(arm,{'native_pairs':0,'C_pair_roots':0})
                    target['native_pairs']+=1
                    target['C_pair_roots']+=bool(r['values'].get('C_pair_potential'))
                    add_counter(target,r,('verdicts','values','causes'))
            if record['overlap'] is not None:
                result['matched_core_pairs']+=1
                for near,classes in zip(('5','9'),record['overlap'],strict=True):
                    cursor=result['overlap'][near]
                    for eq in classes:
                        key='|'.join(eq['arms'])
                        cursor['all_scoped_classes']+=1
                        cursor['all:'+key]+=1
                        if eq['potential']:
                            cursor['C_classes']+=1
                            cursor['C:'+key]+=1
        result['E0'].update(r['verdict'] for r in case['E0'])
        mixed=case['evolution'].get('mixed',{}).get('transitions',[])
        ok=[r for r in mixed if r['verdict']=='verified_transition']
        result['per_case'][case['case']]={'scene':case['scene'],'candidate_transitions':len(mixed),
             'verified_transitions':len(ok),'distinct_verified_address_sequences':len({tuple(r['pts']) for r in ok}),
             'counterfactual_sequences':len({tuple(r['pts']) for r in ok if r['C_counterfactual']})}
        for mode,data in case['evolution'].items():
            cell=result['evolution'].setdefault(mode,{'counts':Counter(),'states':Counter(),
                                                    'bracket_seconds':[],'example':None})
            cell['counts']['unwitnessed_relations']+=data['unwitnessed_relations']
            cell['counts']['join_attempts']+=data['join_attempts']
            actual=set(); counter=set(); strict=set()
            for r in data['transitions']:
                cell['counts'][r['verdict']]+=1
                if r['verdict']!='verified_transition':
                    continue
                key=tuple(r['pts'])
                actual.add(key)
                cell['counts'][f'verified_{len(key)}_endpoints']+=1
                cell['states'][' → '.join(r['states'])]+=1
                if r['C_counterfactual']:
                    counter.add(key)
                if r['C_two_non_environment_layers']:
                    strict.add(key)
                if cell['example'] is None:
                    cell['example']=r|{'case':case['case'],'time_base':case['time_base']}
            cell['counts']['distinct_verified_sequences']+=len(actual)
            cell['counts']['counterfactual_sequences']+=len(counter)
            cell['counts']['counterfactual_two_non_environment_layers']+=len(strict)
            from fractions import Fraction
            ratio=Fraction(case['time_base'])
            cell['bracket_seconds'].extend(float((p[-1]-p[0])*ratio) for p in actual)
    for cell in result['evolution'].values():
        bounds=cell.pop('bracket_seconds')
        cell['verified_bracket_seconds']={'min':min(bounds),'median':median(bounds),'max':max(bounds)} if bounds else None
    return result


def nomination(rows):
    score={}
    for case in rows:
        for mode,entries in case['baselines'].items():
            arm=score.setdefault(mode,{})
            for name,answers in entries.items():
                value=arm.setdefault(name,Counter())
                value['cases']+=1
                for key in ('role_total','roles','ordered_total','ordered','addresses','new_addresses',
                            'local_routes','measurement_roots','reachable_old_addresses',
                            'verified_episode_address_sequences','verified_counterfactual_address_sequences'):
                    if key in answers:
                        value[key]+=answers[key]
    return score


def export(root,archive,dest):
    dest.mkdir(parents=True,exist_ok=True)
    statuses={}; by_key={}; scored={}
    tagged={}
    for suite in SUITES:
        _,profile,names=iter_suite(root,archive,suite)
        data=[]
        receipt=[]
        for case in names:
            path=root/'audit'/profile/f'{case}.json.gz'
            if path.is_file():
                checked=read_gzip(path)
                data.append(checked)
                by_key[profile,case]=checked
                status=read(root/'experiment'/profile/case/'done.json')
                receipt.append({'case':case,'profile':profile,'sha256':status['sha256'],
                                'inputs':status['inputs'],'seconds':status['seconds'],
                                'peak_rss_bytes':status['peak_rss_bytes']})
        statuses[suite]=fold(data)
        groups=defaultdict(list)
        for row in data:
            groups[row['scene']].append(row)
        statuses[suite]['scenes']={s:fold(values) for s,values in groups.items()}
        statuses[suite]['missing']=sorted(set(names)-{r['case'] for r in data})
        statuses[suite]['seconds_by_case']=sum(r['seconds'] for r in receipt)
        statuses[suite]['peak_rss_bytes']=max((r['peak_rss_bytes'] for r in receipt),default=0)
        tagged[suite]=receipt
        book=root/f'nomination-{suite}.json'
        if book.is_file():
            scored[suite]=read(book)
            statuses[suite]['nomination']=nomination(scored[suite])
    engineering={}
    for target in ('query-check','amr'):
        p=root/target/'report.json'
        if p.is_file():
            engineering[target]=read(p)
    legacy.save(dest/'summary.json',{'cohorts':statuses,'environment':read(root/'environment.json'),
                                    'unique_sources':len({r['asset_id'] for r in by_key.values()}),
                                    'cases':len({r['case'] for r in by_key.values()}),
                                    'engineering':engineering})
    dump_gzip(dest/'per-comparison.json.gz',list(by_key.values()))
    dump_gzip(dest/'nomination.json.gz',scored)
    legacy.save(dest/'receipts.json',tagged)
    regression=root/'regression-result.json'
    if regression.is_file():
        legacy.save(dest/'regression.json',read(regression))
    columns=('suite','case','scene','mode','candidate_transitions','verified_transitions',
             'counterfactual_transitions','unique_verified_sequences')
    with (dest/'evolution.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
        w.writeheader()
        for suite in SUITES:
            _,profile,names=iter_suite(root,archive,suite)
            for name in names:
                row=by_key.get((profile,name))
                if row:
                    for mode,data in row['evolution'].items():
                        valid=[r for r in data['transitions'] if r['verdict']=='verified_transition']
                        w.writerow({'suite':suite,'case':name,'scene':row['scene'],'mode':mode,
                                    'candidate_transitions':len(data['transitions']),'verified_transitions':len(valid),
                                    'counterfactual_transitions':sum(r['C_counterfactual'] for r in valid),
                                    'unique_verified_sequences':len({tuple(r['pts']) for r in valid})})
    print({s:v['cases'] for s,v in statuses.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    export(args.root.resolve(),args.archive.resolve(),args.output.resolve())
