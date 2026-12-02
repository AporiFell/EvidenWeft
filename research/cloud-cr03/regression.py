"""Direct release-channel ablation and frozen input checks."""
import argparse
from pathlib import Path
import subprocess
import sys

from media import legacy
from runner import read,digest


def check(root):
    video=root/'data/media/cr03-join-0-episode/source.mp4'
    runtime=root/'data/runtime/plugin/python/index_video.py'
    base=root/'regression'
    rows=[]
    for mode,args in [('release',[]),('drop-D1',['--disable-dimensions','D1'])]:
        d=base/mode
        d.mkdir(parents=True,exist_ok=True)
        subprocess.run([sys.executable,'-B',runtime,'--video',video,'--out',d,*args],
                       stdout=subprocess.DEVNULL,check=True)
        rows.append([p for f in read(d/'catalog.json')['frames'] for p in f['nominations']])
    a,b=rows
    without=[v for v in a if v['dimension_id']!='D1']
    assert without==b
    assert len(a)>len(b)
    q=read(root/'query-check/report.json')
    amr=read(root/'amr/report.json')
    assert q['existing_reasons_preserved'] and q['query_attachments']==0
    assert amr['automatic_attachments']==0 and amr['amr_disabled_same_source']
    assert q['independent_original_same_sha']==amr['explicit_original_attachment']
    prior=Path(__file__).resolve().parents[1]/'cloud-cr02/results/summary.json'
    old=read(prior)['cr01_fixed_replay']
    assert old['fixed_count']==28 and old['R0']['strict_pairs']==7 and old['R0']['eligible']==194
    output={'source_sha256':digest(video),'D1_reasons_removed':len(a)-len(b),
            'other_reasons_preserved':len(b),'matching_native_attachment':q['independent_original_same_sha'],
            'cr02_frozen_summary_sha256':digest(prior),'prior_baseline_receipt_verified':old['fixed_count'],
            'old_private_B0_rerun':False}
    legacy.save(root/'regression-result.json',output)
    print(output)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    args=cli.parse_args()
    check(args.root.resolve())
