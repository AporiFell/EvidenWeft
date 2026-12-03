"""Run per-case native delivery and scope experiments with independent checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from replay import HERE, read, dump


def run(args):
    names=read(args.root/f'{args.split}.json')
    if args.select:
        names=[name for name in names if name in args.select]
    log_root=args.out/'logs'
    log_root.mkdir(parents=True,exist_ok=True)

    def case(name):
        shared=[str(args.root),str(args.out),args.split,sys.executable,name]
        commands=[
            ('warm',[sys.executable,'-B',HERE/'warm.py',args.root,args.out,name]),
            ('search',['node',HERE/'runtime.mjs',*shared]),
            ('scope',['node',HERE/'scopes.mjs',*shared]),
        ]
        outcomes={}
        for step,command in commands:
            log=log_root/f'{name}-{step}.log'
            with log.open('w') as f:
                outcomes[step]=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT).returncode
            if outcomes[step]:
                print(name,step,'failed',log,flush=True)
                break
        else:
            print(name,'completed real native tools and scope comparison',flush=True)
        return name,outcomes

    outcomes={}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for name,result in pool.map(case,names):
            outcomes[name]=result
    dump(args.out/f'run-{args.split}.json',outcomes)
    return any(count for row in outcomes.values() for count in row.values())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('split',choices=('development','holdout'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--select',nargs='+')
    raise SystemExit(run(parser.parse_args()))
