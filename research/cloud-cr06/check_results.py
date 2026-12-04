"""Verify the public measurement, applicability, evaluation, and native receipt contract."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

from PIL import Image

from reference import read, digest, HERE, DIMS
from analysis import ARMS, point_cases, count


def check(root):
    src=read(root/'sources.json')
    assert len(src)==41 and len({r['sha256'] for r in src.values()})==41
    assert Counter(s['cohort'] for s in src.values())=={'exposed':35,'holdout':6}
    assert len(read(root/'holdout-rubrics.json.gz'))==6
    for case,header in src.items():
        artifact=read(root/header['measurements_and_delivery'])
        scores,origins,delivery=(artifact[k] for k in ('scores','origins','delivery'))
        matrix=read(root/header['matrix'])
        forecast=read(root/header['forecast'])
        assert all(obj['sha256']==header['sha256'] and obj['time_base']==header['time_base']
                   for obj in (scores,origins,delivery))
        assert origins['clock']==sorted(set(origins['clock']))
        assert len(origins['clock'])==header['native_frames']
        assert len(set(map(int,origins['native'])))==header['native_frames']
        assert set(matrix['B_native'])==set(origins['pools'])
        code=point_cases(origins['native'])
        for mod in ('A_nominations','A_display_column','B_native','C_sparse'):
            for pool,properties in matrix[mod].items():
                for d,r in properties.items():
                    assert r['B'] in (0,1)
                    assert r['n']==len(origins['pools'][pool])==r['pass']+r['fail']+r['unknown']
                    assert r['weight']==(r['pass']/r['n'] if r['n'] else None)
                    assert r['interval']==([r['weight'],(r['pass']+r['unknown'])/r['n']] if r['n'] else None)
                    assert set(origins['pools'][pool])==set(r['passed_pts']+r['failed_pts']+r['unknown_pts'])
                    if mod=='B_native':
                        assert count(origins['pools'][pool],code[d])['passed_pts']==r['passed_pts']
                    if mod=='B_native' and pool==d and r['n']:
                        assert r['weight']==1
        for d in scores['range_recoveries']:
            assert not set(d['retained'])&set(d['new'])
            assert set(d['passed'])==set(d['retained'])|set(d['new'])
            assert set(d['passed'])<=set(d['investigated_pts'])
        for key in ARMS:
            p=delivery['rank_requests'][key]
            assert len(p)==len(set(p))==scores['matched'][key]['actual_read_count']
            assert set(p)<=set(map(int,delivery['explicit_native_originals']))
            assert p==scores['matched'][key]['selected']
        assert len({len(v) for v in delivery['rank_requests'].values()})==1
        assert all(origins['native'][p]['rgb_sha256']==row['pixel_sha256']
                   for p,row in delivery['explicit_native_originals'].items())
        partitions=scores['partitions']
        train=set(partitions['0'])|set(partitions['2'])
        for q in forecast:
            assert set(q['test_pts']).isdisjoint(train) and set(q['test_pts'])<=set(partitions[str(q['q'])])
            assert set(q['root_overlap_pts'])<=set(q['test_pts'])
        assert not delivery['automatic_metadata_attachments']
    for pic in read(root/'witnesses/index.json'):
        target=root/pic['file']
        assert digest(target)==pic['png_sha256']
        with Image.open(target) as im:
            assert im.size==(320,180)
            assert sha256(im.tobytes()).hexdigest()==pic['rgb_sha256']
    hosts=read(root/'host-check.json')
    assert len(hosts)==2
    for case,h in hosts.items():
        assert h['source_sha256']==src[case]['sha256'] and h['automatic_attachments']==0
        assert h['modes']['A']['explicit']==h['modes']['D']['explicit']
        assert h['off_catalogue_pts'] in h['originals']
    forms=read(root/'forms.json')
    assert forms['models_run']==0 and len(forms['actual_tool_ids'])==39 and len(forms['tasks'])==12
    for t in forms['tasks']:
        assert t['results']['weighted_form']['profiles']==t['qualified']==t['results']['direct_attribute_filter']['profiles']
        assert all(len(x[0])<=3 for x in t['questions'])
    extra=read(root/'full-duration-exploratory.json.gz')
    assert len(extra)==41
    assert all(all(x['test_q'] not in x['training_q'] for v in r['choices'].values() for x in v) for r in extra)
    for record in read(root/'recursive-order-exploratory.json.gz'):
        a,b=record['orderings'].values()
        assert a['native_composite']==b['native_composite']
    with (root/'counts.csv').open(encoding='utf8') as f:
        assert sum(1 for _ in csv.DictReader(f))>7000
    assert read(root/'example-form-result.json')['condition_summary']['matches']==5
    print('Verified 41 exact-clock matrices, disjoint forecasts, resolved candidate forms and native receipts.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('results',type=Path,nargs='?',default=HERE/'results')
    check(parser.parse_args().results)
