"""Turn an existing proof or supported snapshot into a real VisuReach AMR request."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

from evidence import current_proofs,pair_support,support_extent,transitions
from fixtures import legacy
from runner import read_gzip

PLUGIN='53b0310372c3533941e9179b130f5ef70584f4f4'


def job(root,case,profile):
    doc=read_gzip(root/'runs'/profile/case/'comparison.json.gz')
    source=root/'data/media'/case/'source.mp4'
    stream,clock=legacy.probe(source)
    proofs=list(current_proofs(doc))
    if not proofs:
        return None
    links=transitions([x for x in doc['comparisons'] if 'near' in x['modes']])
    roots={r['comparison_roots'][0] for r in links}
    item,relation=max(proofs,key=lambda it:(it[0]['root'] in roots,it[1]['geometry']['relative_change_px']))
    groups=pair_support(item,relation)
    rects=[np.asarray(support_extent(g,item,k)) for g in groups for k in (0,1)]
    low=np.maximum(0,np.min([r[:2] for r in rects],axis=0)-8)
    high=np.minimum([stream['width'],stream['height']],np.max([r[:2]+r[2:] for r in rects],axis=0)+8)
    box=[*map(int,low),*map(int,high-low)]
    return {'case':case,'source_path':str(source),'source_sha256':doc['source_sha256'],
            'pts':item['pts'],'bounds_seconds':item['seconds'],'time_base':doc['time_base'],'clock':clock,
            'width':stream['width'],'height':stream['height'],'native_roi':box,'comparison_root':item['root'],
            'relation':relation['relation'],'support_xy':[g['after'] for g in groups]}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('visureach',type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    dest=root/'amr'
    dest.mkdir(exist_ok=True)
    plugin=root/'visureach-research'
    plugin.mkdir(exist_ok=True)
    archive=root/'visureach-research.tar'
    subprocess.run(['git','-C',args.visureach,'archive','--output',archive,PLUGIN],check=True)
    subprocess.run(['tar','-xf',archive,'-C',plugin],check=True)
    archive.unlink()
    for case in ('cr02-local-pan-0','cr02-together-0','cr02-layered-0','cr02-pivot-0'):
        request=job(root,case,'scale')
        if request is None:
            print(case,'no defensible geometry for refinement',flush=True)
            continue
        path=dest/(case+'-request.json')
        legacy.save(path,request)
        subprocess.run(['node',Path(__file__).with_name('amr_bridge.mjs'),plugin,path,
                        dest/case,sys.executable],check=True)
