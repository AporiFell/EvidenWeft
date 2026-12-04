"""Re-generate exactly the four exposed CR-01 to CR-03 regression clips."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import cv2

RESEARCH=Path(__file__).resolve().parent.parent


def prepare(family,root):
    cv2.setNumThreads(1)
    if family=='cr01':
        sys.path.insert(0,str(RESEARCH/'cloud-cr01'))
        import fixture as legacy
        specs=legacy.cases()
        render=legacy.frames
        selected=('approach-00','quiet-00')
    elif family=='cr02':
        sys.path.insert(0,str(RESEARCH/'cloud-cr02'))
        import fixtures
        legacy=fixtures.legacy
        specs=fixtures.specs()
        render=fixtures.render
        selected=('cr02-layered-0',)
    else:
        sys.path.insert(0,str(RESEARCH/'cloud-cr03'))
        import media
        legacy=media.legacy
        specs=media.specs('development')
        render=media.render
        selected=('cr03-join-0-episode',)
    root.mkdir(parents=True,exist_ok=True)
    chosen=[s for s in specs if s['name'] in selected]
    assert sorted(s['name'] for s in chosen)==sorted(selected)
    with patch.object(legacy,'frames',render):
        for spec in chosen:
            legacy.generate(root,spec)
    legacy.save(root/'cr06-basis.json',list(selected))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('family',choices=('cr01','cr02','cr03'))
    cli.add_argument('root',type=Path)
    a=cli.parse_args()
    prepare(a.family,a.root.resolve())
