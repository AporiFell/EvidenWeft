"""Compare actual artefacts, then score separately sealed original-image evidence."""
import argparse
from collections import Counter
from fractions import Fraction
import gzip
import json
from pathlib import Path

from candidate import digest, read, write


def normalized(value):
    if isinstance(value,dict):
        return {k:normalized(v) for k,v in value.items() if k not in {
            'source_path','video_path','catalog_path','analysis_path','index_path','wave_path','delivery_records'}}
    if isinstance(value,list):
        return [normalized(v) for v in value]
    return value


def tree(root):
    return {p.relative_to(root).as_posix():p.read_bytes() for p in
            [*root.glob('python/*.py'),*(root/'vendor/P2_24').rglob('*')]
            if p.is_file() and '__pycache__' not in p.parts}


def source_audit(stage, baseline, frozen):
    from hashlib import sha256
    a = tree(baseline)
    w = tree(stage/'tag/plugin')
    p = tree(stage/'release/package')
    assert a == w and set(w) == set(p) and tree(stage/'tag-lf/plugin') == p
    compare = {k:[w[k].count(b'\r\n'),p[k].count(b'\r\n')] for k in w if w[k]!=p[k]}
    assert all(w[k].replace(b'\r\n',b'\n') == p[k].replace(b'\r\n',b'\n') for k in compare)
    sig = lambda raw:sha256(json.dumps({k:sha256(v).hexdigest() for k,v in sorted(raw.items())},sort_keys=True).encode()).hexdigest()
    audit = {'files':len(w),'windows_sha256':sig(w),'release_sha256':sig(p),
             'historical_b0_sha256':frozen['runtime_tree_sha256'],
             'tag_export_lf_equal_to_release':True,
             'different_line_endings_count':len(compare),'different_line_endings':compare,
             'release_asset_sha256':digest(stage/'release/local-dsh-video-observer-0.6.0.tgz')}
    assert audit['windows_sha256'] == frozen['runtime_tree_sha256']
    assert audit['release_asset_sha256'] == frozen['release_tgz_sha256']
    return audit


def image_evidence(pts, rubric, timebase):
    ordered = sorted(set(pts))
    hits = {name:[p for p in ordered if any(lo<=p<=hi for lo,hi in rule['windows'])]
            for name,rule in rubric['roles'].items()}
    combinations = []
    for roles in rubric['chains']:
        previous = float('-inf')
        for name in roles:
            found = next((p for p in hits[name] if p>previous), None)
            if found is None:
                break
            previous = found
        else:
            combinations.append(roles)
    brackets = {}
    for a,b in rubric['brackets']:
        width = min((j-i for i in hits[a] for j in hits[b] if j>i),default=None)
        brackets[f'{a}:{b}'] = float(width*Fraction(timebase)) if width is not None else None
    return {'roles':sum(map(bool,hits.values())),'role_total':len(hits),
            'chains':len(combinations),'chain_total':len(rubric['chains']),
            'witnesses':hits,'bracket_seconds':brackets}


def run(args):
    stage = args.stage
    frozen = read(Path(__file__).resolve().parents[2]/'benchmark/B0.json')
    audit = source_audit(stage,args.runtime,frozen)
    lock = read(args.stage13/'evaluation-lock.json')
    truth = args.stage13/'fine-rubric.json'
    assert digest(truth)==lock['files'][truth.name]
    rubric = {k:v for k,v in read(truth).items() if isinstance(v,dict) and 'roles' in v}
    result = {}
    sources = {}
    for root in args.candidates:
        for case in root.iterdir():
            if not (case/'binding.json').is_file():
                continue
            name = case.name
            assert name not in result
            binding = read(case/'binding.json')
            assert all(digest(case/p)==sha for p,sha in binding['files'].items())
            cat = read(case/'catalog.json')
            routes = read(case/'routes.json')
            receipt = read(case/'relations-receipt.json')
            clock = read(case/'manifest.json')
            assert cat['source']['sha256'] == routes['source_sha256'] == binding['source_sha256']
            row = {'source_sha256':binding['source_sha256'],'total_source_pts':clock['source_frame_count'],
                   'candidate_catalogue':len(cat['frames']),'runtime_seconds':binding['seconds'],
                   'relations':receipt,
                   'address_only_e_routes':sum(len(x['pts'])==len(x['catalogue_addresses']) for x in routes['evolution']),
                   'e_unique_timestamp_sequences':len({tuple(x['pts']) for x in routes['evolution']})}
            base = stage/'B0'/name/'index'
            original = args.stage13/'B0'/name/'index'
            if not base.is_dir():
                base = original = args.stage13/'B0-holdout'/name/'index'
            else:
                release = stage/'published-bytes'/name/'index'
                off = stage/'d1-off'/name/'index'
                assertions = {}
                for file in ('catalog.json','index.json','wave.json'):
                    actual = normalized(read(base/file))
                    assert actual == normalized(read(original/file)), (name,file,'frozen B0')
                    assert actual == normalized(read(release/file)), (name,file,'release bytes')
                    assertions[file] = {'replay':digest(base/file),'historical':digest(original/file),
                                        'release_repeat':digest(release/file)}
                nom = lambda folder:[n for f in read(folder/'catalog.json')['frames'] for n in f['nominations']
                                     if n['dimension_id']!='D1']
                assert nom(base)==nom(off)
                assert not any(n['dimension_id']=='D1' for f in read(off/'catalog.json')['frames'] for n in f['nominations'])
                sources[name] = {'source_sha256':read(base/'manifest.json')['video_sha256'],
                                 'baseline_checked':assertions,'D2_to_D6_unchanged':True}
            old = read(base/'catalog.json')
            assert old['source']['sha256'] == binding['source_sha256']
            row['baseline_catalogue'] = len(old['frames'])
            if name in rubric:
                pts = [p['pts'] for p in cat['frames']]
                baseline_pts = [p['pts'] for p in old['frames']]
                time_base = cat['source']['time_base']
                assert time_base == rubric[name]['time_base']
                row['image_evidence'] = {k:image_evidence(p,rubric[name],time_base)
                                         for k,p in (('B0',baseline_pts),('full',pts))}
                # Independent endpoints were frozen previously. This is time alignment only.
                aligned = []
                for target in rubric[name]['chains']:
                    count = sum(image_evidence(seq['pts'],{**rubric[name],'chains':[target]},time_base)['chains']
                                for seq in routes['evolution'])
                    aligned.append({'independent_chain':target,'temporal_overlap_e_sequences':count})
                row['evolution_vs_independent_targets'] = aligned
            result[name] = row
    assert len(sources)==17 and len(result)==19
    write(stage/'provenance.json',audit|{'cases':sources})
    write(stage/'regression.json',result)


def check_ablations(stage):
    def measurement(folder):
        with gzip.open(folder/'measurements.json.gz','rt',encoding='utf8') as file:
            return json.load(file)
    base = measurement(stage/'pilot/robot')
    totals = {}
    for option in ('R0','R3','R4','E'):
        changed = measurement(stage/f'ablation-{option}')
        assert len(base['comparisons']) == len(changed['comparisons'])
        for a,b in zip(base['comparisons'],changed['comparisons'],strict=True):
            assert a['root']==b['root'] and a['correspondence']==b['correspondence']
            for arm in ('R1','R3','R4'):
                assert (not b['arms'].get(arm) if arm==option else a['arms'][arm]==b['arms'][arm])
            assert (not b.get('R0') if option=='R0' else a.get('R0')==b.get('R0'))
        if option=='E':
            assert not changed['evolution']
        else:
            assert option not in changed['evolution']
            assert all(val==base['evolution'][arm] for arm,val in changed['evolution'].items())
        totals[option]={'roots_checked':len(changed['comparisons']),
                        'permitted_evolution_change_only':option in {'R3','R4','E'}}
    write(stage/'ablations.json',totals)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--stage',type=Path,required=True)
    cli.add_argument('--stage13',type=Path)
    cli.add_argument('--runtime',type=Path)
    cli.add_argument('--candidates',type=Path,nargs='+')
    cli.add_argument('--ablations',action='store_true')
    args = cli.parse_args()
    if args.ablations:
        check_ablations(args.stage)
    else:
        run(args)
