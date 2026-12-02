"""Export native counterfactual images and sampled support overlays."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from media import legacy
from runner import digest,read,read_gzip
from relation import decode


def read_pixels(root,case):
    video=root/'data/media'/case/'source.mp4'
    stream,clock=legacy.probe(video)
    rasters=decode(video,stream,clock)
    return {p['pts']:rgb[...,::-1] for p,rgb in zip(clock,rasters,strict=True)}


def select(root,case,good):
    review=read_gzip(root/'audit/scale'/f'{case}.json.gz')
    verdicts=review['evolution']['mixed']['transitions']
    if good:
        priority=('counterfactual','verified_transition')
    else:
        priority=('intermediate_native_support_failed','layer_switch','endpoint_measurement_unverified')
    for purpose in priority:
        eligible=[v for v in verdicts if (v['C_counterfactual'] if purpose=='counterfactual' else v['verdict']==purpose)]
        if eligible:
            row=min(eligible,key=lambda x:(len(x['pts']),x['pts']))
            proof=read_gzip(root/'experiment/scale'/case/'measurements.json.gz')['evolution']['mixed']
            native=next(p for p in proof['chains']+proof['extended']
                        if all(p[k]==row[k] for k in ('pts','keys','roots')))
            return row,native
    return None


def export(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    options=[(s,list(legacy_case)) for s,legacy_case in (
        ('holdout',read(root/'data/holdout.json')),('development',read(root/'data/development.json')))]
    result=[]
    for suite,names in options:
        for passing in (True,False):
            order=sorted(n for n in names if n.endswith('-episode'))
            if not passing:
                order.sort(key=lambda n:'screen' not in n)
            for case in order:
                selected=select(root,case,passing)
                if selected is None:
                    continue
                row,proof=selected
                alternate=case.rsplit('-',1)[0]+'-control'
                labels=read(root/'data/rubric'/f'{case}.json')
                times=row['pts']
                sheet=Image.new('RGB',(len(times)*320,432),'#202632')
                drawn=ImageDraw.Draw(sheet)
                references=[]
                sides=[(case,read_pixels(root,case)),(alternate,read_pixels(root,alternate))]
                first,last=labels['frames'][0]['pts'],labels['frames'][-1]['pts']
                assert all(np.array_equal(sides[0][1][p],sides[1][1][p]) for p in (first,last))
                for side,(name,pixels) in enumerate(sides):
                    for col,pts in enumerate(times):
                        raster=pixels[pts]
                        image=Image.fromarray(raster)
                        path=dest/f'{case}-{"pass" if passing else "fail"}-{side}-pts-{pts}.png'
                        image.save(path)
                        references.append({'case':name,'pts':pts,'file':path.name,'png_sha256':digest(path),
                                           'decoded_rgb_sha256':sha256(raster.tobytes()).hexdigest()})
                        x,y=col*320,side*196
                        sheet.paste(image,(x,y))
                        drawn.text((x+6,y+181),f'{name}  PTS {pts}',fill='white')
                        if side==0:
                            tracks=proof['paths'][0] if col==0 else proof['paths'][col-1]
                            for group,color in zip(tracks,('#ffe147','#6de6ff'),strict=True):
                                for track in group:
                                    p=track[0 if col==0 else -1]
                                    drawn.ellipse([x+p[0]-3,y+p[1]-3,x+p[0]+3,y+p[1]+3],
                                                 outline=color,width=2)
                drawn.text((7,398),row['verdict']+'   |   Counterfactual support: '+str(row['C_counterfactual']),fill='white')
                drawn.text((7,416),'Native frames on matched source PTS. Circles are tracked samples, not physical identities.',fill='#dce4f2')
                photo=dest/f'{suite}-{"verified" if passing else "rejected"}.png'
                sheet.save(photo)
                result.append({'cohort':suite,'case':case,'counterpart':alternate,'assessment':row,
                               'time_base':labels['stream']['time_base'],'equal_clip_endpoints_pts':[first,last],
                               'equal_endpoint_rgb_sha256':[sha256(sides[0][1][p].tobytes()).hexdigest()
                                                            for p in (first,last)],
                               'images':references,'sheet':photo.name,'sheet_sha256':digest(photo)})
                break
    legacy.save(dest/'index.json',result)
    print(len(result),'witness sheets',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    export(args.root.resolve(),args.output.resolve())
