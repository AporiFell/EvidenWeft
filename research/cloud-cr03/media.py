"""Deterministic counterfactual episodes using CR-02's layers and CR-01's encoder."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CR02 = HERE.parent / 'cloud-cr02'
sys.path.insert(0, str(CR02))
import fixtures as prior
from fixtures import legacy
from relation import decode

PANEL = {
    'near': ('approach-00','approach-01','depart-00','together-00','pass-00','occlude-00',
             'camera-00','parallax-00','cr02-approach-0','cr02-together-0','cr02-relay-0',
             'cr02-hinge-0','cr02-tilt-compound-0','cr02-sliding-occlusion-0',
             'cr02-layered-0','cr02-local-pan-0'),
    'scale': ('approach-00','together-00','occlude-00','cr02-relay-0','cr02-hinge-0',
              'cr02-tilt-compound-0','cr02-sliding-occlusion-0','cr02-layered-0'),
}
TEMPLATES = {'development':('join','break','orbit','third'),
             'holdout':('join-turn','reverse-break','screen','relay')}


def specs(split):
    for k,scene in enumerate(TEMPLATES[split]):
        for v in (0,1):
            for different in (False,True):
                yield {'name':f'cr03-{scene}-{v}-'+('episode' if different else 'control'),
                       'scene':scene,'seed':17000+(1000 if split=='holdout' else 0)+10*k+v,
                       'variant':v,'fps':(20,25)[v],'vfr':v==1,
                       'condition':'clean','partition':split,'generator':'cr03-counterfactual-v1',
                       'contrast':different,'pair':f'{scene}-{v}'}


def segment(t, x, y):
    return float(np.clip((t-x)/(y-x),0,1))


def pulse(t, a=.13, b=.43, c=.65, d=.88):
    return segment(t,a,b)-segment(t,c,d)


def positions(spec,t):
    # The caller supplies frame index normalized by the finite source frame count.
    a,b,c=(np.array(x,dtype=float) for x in ([83,91],[153,106],[228,132]))
    scene=spec['scene']
    p=pulse(t)
    together=pulse(t,.10,.58,.70,.94)
    screen=None
    angle=0
    contrast=spec['contrast']
    if scene in ('join','join-turn'):
        a += (25*p if contrast else 0, 0)
        a += (31*together,-15*together)
        b += (31*together,-15*together)
        angle=7*p if scene=='join-turn' else 0
    elif scene in ('break','reverse-break'):
        a += (37*together,-13*together)
        b += (37*together,-13*together)
        if contrast:
            z=pulse(t,.39,.64,.72,.92)
            a += (-33*z, -17*z if scene=='reverse-break' else 0)
    elif scene in ('orbit','relay'):
        if contrast:
            phi=p*.78
            a=b+np.array([-71*np.cos(phi),-71*np.sin(phi)]) + np.array([1, -15*(1-p)])
        if scene=='relay':
            b += (13*together,-7*together)
            c += (-30*together,-31*together)
    elif scene=='third':
        a += (28*together,-22*together)
        b += (28*together,-22*together)
        c += (-50*p,-10*p) if contrast else (28*together,-22*together)
    elif scene=='screen':
        a += (100*p, -10*p if contrast else -59*p)
        screen=(132,92)
    bg=prior.deformation(angle,1.+(.05*p if scene=='reverse-break' else 0.))
    return bg,(a,b,c,screen)


def render(spec):
    with patch.object(prior,'scene_parameters',lambda _scene,t,_v:positions(spec,t)):
        pixels,labels,_,_=prior.render(spec)
    n=len(labels)
    windows = {'early':(.16,.29),'middle':(.43,.58),'late':(.71,.81)}
    roles={r:[i for i in range(n) if a<=i/(n-1)<=b] for r,(a,b) in windows.items()}
    return pixels,labels,roles,('middle',)


def generate(root,split):
    cv2.setNumThreads(1)
    if split=='holdout':
        from protocol import verify
        verify()
    rows=list(specs(split))
    with patch.object(legacy,'frames',render):
        for spec in rows:
            legacy.generate(root,spec)
    trials={}
    for spec in rows:
        name=spec['name']
        video=root/'media'/name/'source.mp4'
        stream,clock=legacy.probe(video)
        rasters=decode(video,stream,clock)
        key=spec['pair']
        if key not in trials:
            trials[key]=(rasters[0].copy(),rasters[-1].copy(),rasters[len(rasters)//2].copy(),[f['pts'] for f in clock])
            continue
        a,b,m,t=trials[key]
        if not (np.array_equal(a,rasters[0]) and np.array_equal(b,rasters[-1])
                and not np.array_equal(m,rasters[len(rasters)//2])
                and t==[f['pts'] for f in clock]):
            raise AssertionError(f'Counterfactual pixel or clock mismatch: {key}')
    legacy.save(root/f'{split}.json',[r['name'] for r in rows])
    print(split,len(rows),'clips; decoded endpoint and clock equality checked',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=TEMPLATES)
    options=cli.parse_args()
    generate(options.root.resolve(),options.split)
