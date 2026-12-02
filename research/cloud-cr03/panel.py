"""Prepare the explicitly exposed historical panel or reuse its checked artifacts."""
import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

from media import PANEL,legacy,prior


def link(source,target):
    if source.exists() and not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(source, target_is_directory=source.is_dir())


def prepare(panel,reuse):
    data=panel/'data'
    data.mkdir(parents=True,exist_ok=True)
    if reuse is not None and (reuse/'environment.json').is_file():
        shutil.copyfile(reuse/'environment.json',panel/'environment.json')
    old={s['name']:s for s in legacy.cases()}
    previous={s['name']:s for s in prior.specs()}
    for name in sorted(set().union(*PANEL.values())):
        if reuse is not None:
            for p in (f'data/media/{name}',f'data/rubric/{name}.json',f'data/predictions/{name}',
                      f'runs/near/{name}',f'runs/scale/{name}'):
                link(reuse/p,panel/p)
        if (data/'media'/name/'source.mp4').is_file():
            continue
        if name in previous:
            with patch.object(legacy,'frames',prior.render):
                legacy.generate(data,previous[name])
        else:
            legacy.generate(data,old[name])
    for name,items in PANEL.items():
        legacy.save(data/f'{name}.json',list(items))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('panel',type=Path)
    parser.add_argument('--reuse',type=Path)
    args=parser.parse_args()
    prepare(args.panel.resolve(),args.reuse.resolve() if args.reuse else None)
