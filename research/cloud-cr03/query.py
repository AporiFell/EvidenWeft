"""Read a source-bound comparison or transition receipt."""
import argparse
import json
from pathlib import Path

from experiment import load
from runner import digest,read,read_gzip


if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('root',type=Path)
    cmd.add_argument('upstream',type=Path)
    cmd.add_argument('case')
    cmd.add_argument('profile',choices=['near','scale'])
    selector=cmd.add_mutually_exclusive_group(required=True)
    selector.add_argument('--pts',type=int,nargs='+')
    selector.add_argument('--root')
    args=cmd.parse_args()
    source,_,receipt=load(args.upstream,args.case,args.profile)
    folder=args.root/'experiment'/args.profile/args.case
    checkpoint=read(folder/'done.json')
    path=folder/'measurements.json.gz'
    if receipt!=checkpoint['inputs']['cr02_result_sha256'] or digest(path)!=checkpoint['sha256']:
        raise ValueError('Evidence checkpoint does not bind the requested source')
    if args.pts and any(p not in source['pts'] for p in args.pts):
        raise ValueError('Address is absent from the native source clock')
    proof=read_gzip(path)
    def matches(row):
        if args.pts:
            return set(args.pts)<=set(row['pts'])
        return args.root==row.get('root') or args.root in row.get('roots',[])
    comparisons=[r for r in source['comparisons'] if matches(r)]
    domains=[r for r in proof['variant'] if matches(r)]
    transitions=[{k:v for k,v in r.items() if k!='paths'}
                 for mode in proof['evolution'].values() for r in mode['chains']+mode['extended'] if matches(r)]
    unique={json.dumps(r,sort_keys=True):r for r in transitions}
    print(json.dumps({'source_sha256':source['source_sha256'],'time_base':source['time_base'],
                      'comparisons':comparisons,'domain_alternatives':domains,'transitions':list(unique.values()),
                      'scope':'discrete image-plane samples',
                      'unmeasured_intervals':'unknown','attachments':[]},ensure_ascii=False))
