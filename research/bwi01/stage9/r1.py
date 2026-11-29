"""Targeted Stage 9 corrections after the initial sealed experiment."""

from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import argparse
import subprocess

import cv2
import numpy as np

from dacf_research.prepare_inputs import ROOT,digest,pattern,read,write
from dacf_research.run import gz_dump,raw_frames
from evidenweft_phase1.source_review import timeline
from partial_modules_stage1.study import root
from partial_modules_stage6.downstream import frames,nominate_arm
from partial_modules_stage6.predict import gzip_json
from partial_modules_stage7.predict import build_feature_input
from partial_modules_stage8.m4 import ScopedForeground
from . import ab,nominate,run
from .material import H,V8,board

OUT=H/'r1'
NEW='scope_holdout'


def material():
    OUT.mkdir()
    src=OUT/'scope_holdout.mkv'
    base=pattern(377,(138,137,157))
    a,b,c=[base.copy() for _ in range(3)]
    for frame,seed,tone in [(a,783,(39,62,90)),(b,322,(220,142,86)),(c,561,(155,217,136))]:
        frame[32:74,42:95]=pattern(seed,tone)[:42,:53]
    feature=np.full((42,62,3),(231,218,187),np.uint8)
    for x in range(2,62,8):
        cv2.line(feature,(x,2),(x+3,12),(176,169,128),1)
    material=[]
    for i in range(105):
        frame=(a if i<38 or i>=84 else c if i<61 else b).copy()
        if 11<=i<=32:
            frame[115:157,193:255]=feature
        material.append(frame)
    subprocess.run(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','320x180','-r','10',
          '-i','pipe:0','-threads','1','-c:v','ffv1','-pix_fmt','bgr0',str(src)],
          input=b''.join(im.tobytes() for im in material),check=True)
    folder=OUT/NEW
    folder.mkdir()
    info,clock=timeline(src)
    ext=[r['pts'] for r in (clock[0],clock[-1])]
    spec={'source':src.relative_to(ROOT).as_posix(),'sha256':digest(src),'time_base':info['time_base'],'extent':ext}
    t=perf_counter()
    raw_frames(src,info,clock,{r['frame'] for r in clock[::2]},folder,spec['sha256'],320)
    decoded_time=perf_counter()-t
    first=nominate_arm(frames(folder),spec,'frozen-first',None)
    write(folder/'first.json',first)
    board(folder,read(folder/'frame_receipts.json'))
    refs={'bounds':[[3700,3800],[6000,6100],[8300,8400]],
          'roles':[{'id':name,'pts':pts,'native_roi':roi} for name,pts,roi in [
              ('early',[600,1000],[193,115,62,42]),('held',[1400,3000],[193,115,62,42]),
              ('after',[3400,3600],[193,115,62,42]),('middle',[4000,5800],[42,32,53,42]),
              ('B',[6400,8200],[42,32,53,42]),('returned',[8500,9800],[42,32,53,42])]],
          'relations':[['early','held','after'],['middle','B','returned']],
          'manual_pts':[[0,400,800],[6800,7200,7600]],'changed_subcells':['0,0/0,0','0,0/1,0','0,0/0,1','0,0/1,1']}
    write(OUT/'assessor.json',refs)
    write(OUT/'spec.json',spec)
    items={str(f.relative_to(ROOT)):digest(f) for f in (
        H/'r1.py', H/'R1_PROTOCOL.md', folder/'frame_receipts.json',folder/'first.json',src,OUT/'spec.json',OUT/'assessor.json')}
    write(OUT/'lock.json',{'items':items,'source_decoded':len(clock),'coarse_images':len(clock[::2]),'seconds':decoded_time})


def subcells(shape,parent_grid=ab.cells):
    output={}
    for name,(x,y,w,h) in parent_grid(shape).items():
        for i,j in product(range(2),repeat=2):
            left,top=x+i*w//2,y+j*h//2
            output[f'{name}/{i},{j}']=[left,top,x+(i+1)*w//2-left,y+(j+1)*h//2-top]
    return output


class LocalComparison(ab.Comparison):
    def __init__(self,rows):
        super().__init__(rows)
        self.by_root={}
        self.valid_masks={}
        self.by_address={row['pts']:row for row in rows.values()}
        self.difference_patches={}

    def pair(self,ref,query,box):
        result=super().pair(ref,query,box)
        self.by_root[result['root']] = result
        return result

    def true_valid(self,key):
        if key not in self.valid_masks:
            slot=self.by_root[key]
            x,y,w,h=slot['analysis_xywh']
            source,target=(self.by_address[p] for p in slot['pts'])
            height,width=source['gray'].shape
            context=slot['outside_context']
            m=np.array(context['affine'])
            xy=np.array(context['fit_points']+context['held_points'])
            error=np.linalg.norm(xy[:,:2]@m[:,:2].T+m[:,2]-xy[:,2:],axis=1)
            used=np.int32(np.rint(xy[error<=context['p90_px']+1e-5,2:]))
            hull=np.zeros((height,width),np.uint8)
            cv2.fillConvexPoly(hull,cv2.convexHull(used),1)
            coverage=cv2.warpAffine(np.ones((height,width),np.float32),m,(width,height))>.999
            mask=(coverage&(hull>0))[y:y+h,x:x+w]
            self.valid_masks[key]=mask
            aligned=cv2.warpAffine(source['gray'].astype(np.float32),m,(width,height))[y:y+h,x:x+w]
            self.difference_patches[key]=np.abs(target['gray'][y:y+h,x:x+w].astype(np.float32)-aligned-slot['offset_8bit'])
        return self.valid_masks[key]

    def verify_same_pixels(self,keys,consistent_count):
        common=np.logical_and.reduce([self.true_valid(key) for key in keys])
        fraction=float(common.mean())
        if not common.any():
            return False,fraction,0,[]
        residuals=[float(self.difference_patches[key][common].mean()) for key in keys]
        supported=(fraction>=ab.MIN_COMMON_FRACTION and all(
            value<=ab.LUMA_BIN if i<consistent_count else
            value>ab.LUMA_BIN and value>self.by_root[key]['context_MAD_8bit']
            for i,(key,value) in enumerate(zip(keys,residuals))))
        return supported,fraction,int(common.sum()),residuals

    def observation(self,query,a,b):
        with patch.object(ab,'cells',subcells):
            result=super().observation(query,a,b)
        for tile in result['cells']:
            for one,other in [('a','b'),('b','a')]:
                if not tile['qualified_comparison_core'][one]:
                    continue
                # Freeze the earliest two valid roots per side. Do not select the best intersection.
                keys=tile['side'][one]['positive_roots'][:2]+tile['side'][other]['localized_difference_roots'][:2]
                qualified,fraction,pixels,residuals=self.verify_same_pixels(keys,2)
                tile.setdefault('core_scope_measurements',{})[one]={'independent_comparison_roots':keys,
                    'actual_common_projection_pixels':pixels,'fraction_of_small_tile':fraction,'recomputed_MAD_8bit':residuals}
                tile['qualified_comparison_core'][one]=qualified
            if tile['difference_against_both']:
                keys=tile['side']['a']['localized_difference_roots'][:2]+tile['side']['b']['localized_difference_roots'][:2]
                qualified,fraction,pixels,residuals=self.verify_same_pixels(keys,0)
                tile['difference_against_both']=qualified
                tile['shared_XD_comparison']={'roots':keys,'valid_pixels':pixels,'fraction':fraction,'MAD_8bit':residuals}
        counts={k:sum(t['qualified_comparison_core'][k] for t in result['cells']) for k in ('a','b')}
        return result|{'core_counts':counts,'contains_independent_two_side_support':bool(counts['a'] and counts['b'])}


def large_patch(worker,state):
    measured,debug=state['measurement'],state['debug']
    cv=nominate.d
    if debug['mask_state']!='above_component_threshold':
        return []
    inherited_total=cv.COMPONENTS['max_component_area_fraction']
    if debug['raw_above_threshold']>worker.size[0]*worker.size[1]*inherited_total:
        return []
    findings=[]
    large=[r for r in debug['raw_components'] if r['first_legacy_stage']=='legacy_local_area']
    if not large:
        return findings
    original,direct=nominate.raster_from_fits(worker,measured)
    ids,_=nominate.components(original)
    for component in large:
        x,y,w,h=component['bbox']
        support=ids[y:y+h,x:x+w]==component['label']
        real_roots=[ref['root'] for ref,plane in zip(measured['fit_refs'],direct)
                    if int((plane[y:y+h,x:x+w]&support).sum())>=component['pixels']/2]
        if len(real_roots)<2:
            continue
        findings.append({'pts':measured['pts'],'source_root':measured['original'],'dimension_id':'D1',
            'role':'extended_registered_residual_region','applicable_region':component['bbox'],
            'actual_comparison_roots':real_roots,'domain':measured['domain']['root'],
            'direction':measured['domain']['selection'],'measured_pixels':component['pixels'],
            'calculation_id':root('m4-observed-difference-region-v9-r1',measured['domain']['root'],component['bbox'],real_roots),
            'scope':'registered contrast footprint; complete object, foreground motion and D3 relationship unassigned'})
    return findings


def own_inputs(name,spec):
    if name!=NEW:
        return run.inputs(name,spec)
    folder=OUT/NEW
    first=[n for group in read(folder/'first.json')['nomination_groups'] for n in group['nominations']]
    return folder,frames(folder),{},first


def predict():
    lock=read(OUT/'lock.json')
    assert all(digest(ROOT/name)==sha for name,sha in lock['items'].items() if name!=str((OUT/'assessor.json').relative_to(ROOT)))
    cases=read(H/'inputs/cases.json')|{NEW:read(OUT/'spec.json')}
    target=OUT/'predictions'
    target.mkdir()
    for name,spec in cases.items():
        if name not in ('shared_structure','three_states','reel','real_a','real_b',NEW):
            continue
        cv2.setRNGSeed(911)
        start=perf_counter()
        folder,rows,_,first=own_inputs(name,spec)
        worker=ScopedForeground(rows)
        destination=target/name
        destination.mkdir()
        stats={}
        for key in ('wide','complement'):
            measure = nominate.run(rows,key) if name==NEW else gzip_json(H/'nomination'/name/f'{key}.json.gz')
            new=[finding for row in measure['states'] for finding in large_patch(worker,row)]
            # Keep the source roots for the actual registration. Augmentation has no extra registration or decoding.
            stats[key]={'added':new,'baseline':measure['old'],'prior_fragment_diagnostic':measure['extra'],
                        'additional_m4_registrations':0,'parent_m4_registrations':measure['registration_attempts']}
            result=nominate.catalog(destination/key,folder,rows,first,measure['old']+new,spec)
            stats[key]['directory']=result
        write(destination/'predictions.json',{'arms':stats,'first':first,'seconds':perf_counter()-start,
             'source_sha256':spec['sha256'],'assessor_read':False})
        print(name,{k:len(r['added']) for k,r in stats.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['material','predict'])
    args=parser.parse_args()
    cv2.setNumThreads(1)
    material() if args.phase=='material' else predict()
