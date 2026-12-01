"""CR-01 encoding and clock verification with new layered, auditable controls."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CR01 = HERE.parent / 'cloud-cr01'
sys.path.append(str(CR01))
import fixture as legacy

WIDTH, HEIGHT = legacy.W, legacy.H
DEVELOPMENT = ('approach', 'depart', 'together', 'pan', 'rotate', 'zoom', 'local-pan',
               'layered', 'large-front', 'independent', 'pivot', 'weak-texture')
HOLDOUT = ('hinge', 'relay', 'sliding-occlusion', 'alternating-parallax', 'tilt-compound', 'pinch')
NAMES = ('environment', 'amber', 'cyan', 'green', 'screen')


def specs():
    for split, scenes, count in (('new-development', DEVELOPMENT, 2), ('new-holdout', HOLDOUT, 4)):
        for n, scene in enumerate(scenes):
            for v in range(count):
                yield {'name': f'cr02-{scene}-{v}', 'scene': scene, 'generator': 'cr02-layered-v1',
                       'partition': split, 'seed': 16000 + 20*n + v + (2000 if split=='new-holdout' else 0),
                       'fps': (20,25,10,20)[v], 'vfr': v in (1,3), 'variant': v,
                       'condition': 'compressed' if v==3 else 'clean'}


def translation(x, y):
    return np.array([[1.,0.,x],[0.,1.,y]])


def hom(a):
    return np.vstack((a,[0.,0.,1.]))


def deformation(angle, scale=1., center=(160.,90.)):
    return cv2.getRotationMatrix2D(center, angle, scale)


def scene_parameters(scene, u, v):
    a, b, c = np.array([78.,91.]), np.array([177.,95.]), np.array([248.,130.])
    bg = translation(0, 0)
    overlay = None
    a += (0, 2*v)
    b += (0, -2*v)
    w = min(1., max(0., (u-.12)/.53))
    tail = max(0., (u-.62)/.38)
    if scene in ('approach','local-pan'):
        a += (60*w, 3*w)
    if scene == 'depart':
        a += (53*(1-w), 1)
    if scene in ('together','relay'):
        a += (43*w+28*tail, -8*w)
        b += (43*w-24*tail if scene=='relay' else 43*w+28*tail, -8*w)
    if scene in ('pan','local-pan','layered','alternating-parallax'):
        bg = translation(19*w, -7*w)
    if scene in ('rotate','tilt-compound'):
        bg = deformation(14*w)
    if scene == 'zoom':
        bg = deformation(0,1+.16*w)
    if scene in ('layered','alternating-parallax'):
        a += (-9*w, 5*w)
        b += (-26*w + (25*tail if scene=='alternating-parallax' else 0), 2*w)
        c += (5*w,-3*w)
    if scene in ('independent','pinch'):
        a += (44*w, 12*np.sin(np.pi*w))
        b += (-20*w, -16*w)
        c += (4*w, -36*w + 23*tail)
    if scene in ('pivot','hinge'):
        # Equal projected radius around cyan, changing projected direction.
        center = b.copy()
        angle = w*(1.15 if scene=='hinge' else .85)
        a = center + np.array([-63*np.cos(angle),-63*np.sin(angle)])
        if scene=='hinge':
            a += (14*tail, 4*tail)
            b += (14*tail, 4*tail)
    if scene in ('sliding-occlusion','tilt-compound'):
        a += (128*w, 0)
        if scene == 'sliding-occlusion':
            overlay = (148.,95.)
    if scene == 'large-front':
        a = np.array([125+42*w,94-6*w])
        b = np.array([231+9*w,41.])
    return bg, (a,b,c,overlay)


def make_texture(rng, width, height, colors, weak=False):
    standard = 7 if weak else 32
    base = np.uint8(np.clip(rng.normal(colors, standard, (height,width,3)), 0, 255))
    if not weak:
        for _ in range(max(12, width*height//380)):
            x,y = rng.integers([0,0],[width,height])
            cv2.circle(base,(int(x),int(y)),int(rng.integers(2,6)),
                       tuple(map(int, rng.integers(30,230,3))),-1, cv2.LINE_8)
    return base


def render(spec):
    scene, v = spec['scene'], spec['variant']
    rng = np.random.default_rng(spec['seed'])
    background = make_texture(rng,WIDTH,HEIGHT,(95,116,123),scene=='weak-texture')
    sizes = [(40+2*v,36),(39,37+2*v),(37,33),(33,65)]
    if scene=='large-front':
        sizes[0] = (190,112)
    sprites = [make_texture(rng,w,h,col,scene=='weak-texture')
               for (w,h),col in zip(sizes,[(211,112,25),(37,174,202),(84,183,75),(154,91,142)],strict=True)]
    count = (49,59,30,46)[v]
    rows, labels = [], []
    for i in range(count):
        bg, positions = scene_parameters(scene,i/(count-1),v)
        canvas = cv2.warpAffine(background,bg,(WIDTH,HEIGHT),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        owners = np.zeros((HEIGHT,WIDTH),np.uint8)
        placements = [bg]
        for j, (position, sprite) in enumerate(zip(positions,sprites,strict=True),1):
            if position is None:
                placements.append(None)
                continue
            h,w = sprite.shape[:2]
            xy = np.rint(np.asarray(position)-[w//2,h//2])
            affine = (hom(bg) @ hom(translation(*xy)))[:2]
            placements.append(affine)
            pixels = cv2.warpAffine(sprite,affine,(WIDTH,HEIGHT),flags=cv2.INTER_LINEAR)
            mask = cv2.warpAffine(np.ones((h,w),np.uint8),affine,(WIDTH,HEIGHT),
                                  flags=cv2.INTER_NEAREST).astype(bool)
            canvas[mask] = pixels[mask]
            owners[mask] = j
        visible = [int(np.count_nonzero(owners==j)) for j in range(len(NAMES))]
        labels.append({'affines': [m.tolist() if m is not None else None for m in placements],
                       'visible_areas': visible})
        rows.append(canvas)
    roles = {name:list(range(round(t*(count-1))-1,round(t*(count-1))+2))
             for name,t in [('early',.12),('middle',.52),('late',.88)]}
    return np.stack(rows),labels,roles,('middle',)


def owner_masks(label, sizes, shape):
    """Project geometry annotations for evaluation only, with the same discrete occlusion order."""
    height,width = shape
    owner = np.zeros(shape,np.uint8)
    for j, ((w,h), affine) in enumerate(zip(sizes,label['affines'][1:],strict=True),1):
        if affine is not None:
            valid = cv2.warpAffine(np.ones((h,w),np.uint8),np.asarray(affine),(width,height),
                                   flags=cv2.INTER_NEAREST)==1
            owner[valid] = j
    return owner


def sprite_sizes(spec):
    v = spec['variant']
    return [(190,112) if spec['scene']=='large-front' else (40+2*v,36),
            (39,37+2*v),(37,33),(33,65)]


def prepare_old(root, archive):
    cohorts = json.loads((HERE/'cohorts.json').read_text())
    old_names = set().union(*(p for k,p in cohorts.items() if k.startswith('inherited-')))
    by_name = {r['name']:r for r in legacy.cases()}
    for name in sorted(old_names):
        video = root/'media'/name/'source.mp4'
        label = root/'rubric'/f'{name}.json'
        if video.exists() and label.exists():
            continue
        if archive and (archive/'media'/name/'source.mp4').is_file():
            (root/'media').mkdir(exist_ok=True)
            (root/'rubric').mkdir(exist_ok=True)
            (root/'media'/name).symlink_to(archive/'media'/name, target_is_directory=True)
            label.symlink_to(archive/'rubric'/f'{name}.json')
        else:
            legacy.generate(root,by_name[name])
    for k,names in cohorts.items():
        legacy.save(root/f'{k}.json',names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('suite', choices=['inherited','new-development','new-holdout'])
    parser.add_argument('--reuse-cr01',type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    if args.suite=='inherited':
        prepare_old(root,args.reuse_cr01.resolve() if args.reuse_cr01 else None)
        return
    if args.suite=='new-holdout':
        from freeze import verify
        verify()
    rows = [r for r in specs() if r['partition']==args.suite]
    with patch.object(legacy,'frames',render):
        for spec in rows:
            legacy.generate(root,spec)
    legacy.save(root/f'{args.suite}.json',[r['name'] for r in rows])
    print(args.suite,len(rows),flush=True)


if __name__ == '__main__':
    main()
