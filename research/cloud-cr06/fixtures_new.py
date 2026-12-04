"""New controlled compositions on the CR-04 lossless source/clock renderer."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
recipe = spec_from_file_location('cr04_recipe', HERE.parent / 'cloud-cr04' / 'fixtures.py')
base = module_from_spec(recipe)
recipe.loader.exec_module(base)

SCENES = {
    'dwell-drift': [('stable-before',.05,.19),('drift',.32,.53),('stable-after',.76,.93)],
    'pan-offset': [('pan-only',.22,.36),('local-offset',.58,.72),('after',.84,.97)],
    'flat-interruption': [('before',.12,.23),('missing-visual-support',.46,.54),('after',.76,.88)],
    'step-band': [('before',.10,.25),('small-change',.464,.491),('global-step',.65,.76),('steady-after',.84,.97)],
    'repeat-distractor': [('large-first',.17,.25),('small-middle',.46,.50),('large-late',.73,.81)],
    'zoned-motion': [('left-only',.25,.36),('right-only',.52,.63),('both',.70,.81)],
}


def placement(scene,t,variant):
    ramp,pulse=base.ramp,base.pulse
    a,b,c=np.array([[76.,89.],[153.,97.],[237.,117.]])
    bg=np.zeros(2)
    tiny=0.
    if scene=='dwell-drift':
        a += [53*ramp(t,.29,.61), 9*ramp(t,.29,.61)]
    elif scene=='pan-offset':
        bg=[25*ramp(t,.11,.87),-14*ramp(t,.12,.87)]
        b += [19*pulse(t,.49,.62,.74,.91),-12*pulse(t,.50,.63,.72,.9)]
    elif scene=='flat-interruption':
        a += [56*ramp(t,.26,.68), 0]
    elif scene=='step-band':
        tiny=9*pulse(t,.448,.466,.49,.51)
        c += [-14*ramp(t,.54,.84), 0]
    elif scene=='repeat-distractor':
        c += [-101*(pulse(t,.08,.23,.27,.40)+pulse(t,.63,.78,.82,.93)),-20*pulse(t,.63,.78,.82,.93)]
        tiny=12*pulse(t,.43,.46,.502,.52)
    else:
        a += [43*(ramp(t,.17,.36)+.19*pulse(t,.65,.72,.80,.9)), -9*ramp(t,.17,.36)]
        c += [-42*ramp(t,.45,.61), -13*ramp(t,.45,.61)]
    return base.translation(*bg),(a,b,c,None,[103+tiny,137]),tiny


def render(spec):
    pixels,truth,roles,events=base.render(spec)
    for i, rgb in enumerate(pixels):
        t=i/(len(pixels)-1)
        if spec['scene']=='flat-interruption' and .39<=t<=.59:
            rgb[:]=112
            truth[i]['visible_areas']=[0]*6
            truth[i]['affines']=[None]*6
        elif spec['scene']=='step-band' and .60<=t<=.79:
            # An abrupt measured photometric change across a horizontal region.
            rgb[:108]=np.minimum(rgb[:108].astype(np.uint16)+49,255)
    return pixels,truth,roles,events


def generate(root):
    cv2.setNumThreads(1)
    names=[]
    with patch.object(base,'placement',placement), patch.dict(base.WINDOWS,SCENES), patch.object(base.legacy,'frames',render):
        for i,scene in enumerate(SCENES):
            fast=scene in ('step-band','repeat-distractor')
            name=f'cr06-h-{scene}'
            spec={'name':name,'scene':scene,'partition':'holdout','variant':i%2,'fps':20 if fast else 10,'vfr':True,
                  'length':141 if fast else 86,'condition':'clean','generator':'cr06-composite-v1','seed':90610+i*731}
            base.legacy.generate(root,spec)
            names.append(name)
    base.legacy.save(root/'holdout.json',names)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    generate(cli.parse_args().root.resolve())
