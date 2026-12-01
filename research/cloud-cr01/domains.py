"""Scoped fixed-domain and irregular-domain comparisons with original geometry code."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np

from evaluate import read
from fixture import probe, save
from relation import decode

CASES = ('pulse-00','thin-01','edge-01','approach-00','together-00','occlude-00','camera-00')


def experiment(root, name):
    from local_observation import prepare, pair, irregular_local_residual
    video = root/'media'/name/'source.mp4'
    source = sha256(video.read_bytes()).hexdigest()
    info, clock = probe(video)
    points = {r['pts']: r['frame'] for r in clock}
    size = info['width'], info['height']
    directory = root/'domain-images'/name
    directory.mkdir(parents=True, exist_ok=True)
    prediction = root/'predictions'/name
    measured = read(prediction/'M/relations.json')['structured']
    support = [r for r in measured if r['measurement']['kind']=='connected_difference_pixel_support']
    support.sort(key=lambda r: (-r['measurement']['pixels'],r['measurement']['target_pts']))
    candidate = support[0]['measurement'] if support else None
    a, b = ((candidate['reference_pts'],candidate['target_pts']) if candidate
            else (clock[len(clock)//3]['pts'],clock[2*len(clock)//3]['pts']))
    native = decode(video, info, clock)
    images = {}
    for t in (a,b):
        path = directory/f'{t}.png'
        if not cv2.imwrite(str(path),native[points[t]]):
            raise IOError(path)
        images[t] = prepare(path)
    width, height = size
    proposals = [('fixed_center',[width//4,height//4,width//2,height//2])]
    for y in range(4):
        for x in range(4):
            proposals.append(('fixed_grid',[width*x//4,height*y//4,width*(x+1)//4-width*x//4,
                                           height*(y+1)//4-height*y//4]))
    if candidate:
        x, y = candidate['mask_offset_xy']
        w, h = candidate['mask_size']
        proposals.append(('measured_pixel_support_bbox',[x,y,w,h]))
    records = []
    for kind, box in proposals:
        comparison = pair(images[a], images[b], box, box)
        context = comparison['excluded_context']
        root_id = sha256(f'{source}:{a}:{b}:{box}:heldout-context'.encode()).hexdigest()
        mask = irregular_local_residual(images[b][0], images[a][0], {'outside_context':context}, box)
        row = {'kind':kind, 'native_xywh':box, 'root':root_id, 'comparison_pts':[a,b],
               'heldout_fit':context['state'], 'descriptor_pairs':comparison['raw_descriptor_matches'],
               'rectangular_overlap':comparison['residual']}
        if mask is not None and mask['valid_mask'].any():
            visible = mask['valid_mask']
            flat = np.diff(np.r_[0,visible.astype(np.int8).ravel(),0])
            runs = [[int(a),int(b-a)] for a,b in zip(np.flatnonzero(flat==1),np.flatnonzero(flat==-1),strict=True)]
            row['irregular'] = {'measured_pixels':int(visible.sum()), 'roi_pixels':int(visible.size),
                                'valid_mask_runs':runs,
                                'target_mad_8bit':float(mask['difference'][visible].mean()),
                                'background_mad_8bit':mask['background_mad']}
        records.append(row)
    return {'case':name,'source_sha256':source,'time_base':info['time_base'],'analysis_addresses':[a,b],
            'address_policy':'largest measured M mask' if candidate else 'fixed thirds control',
            'records':records}


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    cv2.setNumThreads(1)
    sys.path.insert(0,str(root/'history/video_observer_offline060/python'))
    save(root/'domain-results.json',[experiment(root,name) for name in CASES])
