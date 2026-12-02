"""Validate the exported aggregates, receipts and native witnesses."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

from PIL import Image
from media import HERE
from runner import read,read_gzip,digest
from protocol import verify


def check(root):
    digest_lock=verify()
    overview=read(root/'summary.json')
    reports=overview['cohorts']
    for suite,count in [('near',16),('scale',8),('development',16),('holdout',16)]:
        assert reports[suite]['cases']==count and not reports[suite]['missing']
    ledger=read_gzip(root/'per-comparison.json.gz')
    assert len({r['asset_id'] for r in ledger})==48
    assert sum(len(r['comparisons']) for r in ledger)==7552
    assert all(b>a and isinstance(a,int) and isinstance(b,int)
               for doc in ledger for a,b in (r['pts'] for r in doc['comparisons']))
    assert reports['holdout']['evolution']['mixed']['counts']['distinct_verified_sequences']==116
    assert reports['holdout']['evolution']['mixed']['counts']['counterfactual_sequences']==59
    assert reports['holdout']['nomination']['A']['E']['verified_counterfactual_address_sequences']==59
    assert reports['holdout']['nomination']['C']['E_routes_only']['addresses']==690
    assert all(x in overview['engineering'] for x in ('amr','query-check'))
    amr=overview['engineering']['amr']
    query=overview['engineering']['query-check']
    assert amr['automatic_attachments']==0 and query['query_attachments']==0
    assert amr['amr_disabled_same_source'] and query['existing_reasons_preserved']
    assert amr['explicit_original_attachment']==query['independent_original_same_sha']
    assert read(root/'regression.json')['other_reasons_preserved']==42
    with (root/'evolution.csv').open() as f:
        assert len(list(csv.DictReader(f)))>100
    image=root/'witnesses'
    witnesses=read(image/'index.json')
    assert len(witnesses)==4
    for row in witnesses:
        assert digest(image/row['sheet'])==row['sheet_sha256']
        assert len(row['equal_endpoint_rgb_sha256'])==2
        for native in row['images']:
            file=image/native['file']
            assert digest(file)==native['png_sha256']
            with Image.open(file) as pic:
                assert pic.size==(320,180)
                assert sha256(pic.tobytes()).hexdigest()==native['decoded_rgb_sha256']
    print('Checked CR-03 protocol, export, archive identities, AMR/query and PNG receipts.',digest_lock)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('results',type=Path,nargs='?',default=HERE/'results')
    check(cli.parse_args().results)
