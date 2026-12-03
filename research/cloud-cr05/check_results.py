"""Automated contract and result verification on compact exported artifacts."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

from PIL import Image

from replay import HERE, read
from export_results import digest, historical, summaries


def check(root):
    rows=read(root/'scores.json.gz')
    assert len({r['sha256'] for r in rows})==31
    assert Counter(r['cohort'] for r in rows)=={'exposed':25,'holdout':6}
    summary=read(root/'summary.json')
    hist=read(root/'historical-replay.json.gz')
    assert summary['historical']=={**historical(hist),
        **{k:{str(n):v for n,v in historical(hist)[k].items()} for k in ('prefix','request_prefix')}}
    for cohort in ('exposed','holdout'):
        assert summary['current'][cohort]==summaries([r for r in rows if r['cohort']==cohort])
    metadata_attachment_count=0
    disclosure=0
    for r in rows:
        receipt=read(root/'receipts'/f"{r['case']}.json.gz")['receipts']
        q,s=receipt['queries'],receipt['scopes']
        assert q['source_sha256']==s['source_sha256']==r['sha256']
        assert sorted(r['source_clock'])==r['source_clock'] and len(set(r['source_clock']))==len(r['source_clock'])
        assert q['time_base']==s['clock_base']
        access = [row['accessCheck'] for row in q['matched'].values()]
        assert all(row==access[0] for row in access)
        for m in q['matched'].values():
            assert len(m['images'])==len(set(m['images']))==6
            assert m['matched_query_calls']==4
            metadata_attachment_count+=sum(x['attachments'] for x in m['calls'] if x['tool']!='delivery_request')
        assert set(q['candidateInventory'])<=set(r['source_clock'])
        assert set(map(int,q['native']))<=set(r['source_clock'])
        grouped=[p for group in q['endpointBundles'] for p in group]
        ids=[x['sequence_id'] for x in q['evolutionFeatures']]
        assert Counter(ids)==Counter(grouped)
        assert Counter(ids)==Counter(x for _,group in q['domainMemberships'] for x in group)
        if s['amr']:
            metadata_attachment_count+=s['amr']['metadata_attachments']
            assert s['amr']['time']['scoped_calculations'] and s['amr']['space']['scoped_calculations']
        if q['disclosure']:
            disclosure+=1
            values=list(q['disclosure'].values())
            assert values[0]['sequence_ids']==values[1]['sequence_ids']==values[2]['sequence_ids']
            assert len(q['disclosure']['dynamic']['initial'])==8
        assert all(x['attachments']==0 for x in q['calls'] if x['tool']!='delivery_request')
    assert disclosure>=2 and metadata_attachment_count==0
    witnesses=read(root/'witnesses/index.json')
    context=read(root/'verified-context-witness.json')
    assert context['native_witness'] in witnesses and context['review']['verification']=='verified_transition'
    assert not context['review']['target_anchor']
    with Image.open(root/'coverage-curves.png') as plot:
        assert plot.width>1000 and plot.height>1000
    for witness in witnesses:
        original=root/witness['file']
        assert digest(original)==witness['png_sha256']
        with Image.open(original) as media:
            assert sha256(media.tobytes()).hexdigest()==witness['native_rgb_sha256']
    cf=read(root/'holdout-counterfactual.json')
    a,b=cf['handover-a'],cf['handover-b']
    assert a[0]==b[0] and a[-1]==b[-1] and a[1]!=b[1]
    assert digest(root/'future-agent-tasks.json')==read(root/'future-agent-rubrics.json')['public_sha256']
    with (root/'coverage.csv').open() as f:
        assert len(list(csv.DictReader(f)))>1000
    print(f'Checked {len(rows)} exact-time sources, all view joins, runtime controls and {len(witnesses)} native witnesses.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',nargs='?',type=Path,default=HERE/'results')
    check(p.parse_args().output)
