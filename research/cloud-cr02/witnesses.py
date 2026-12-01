"""Native PNG and scoped overlays for independently graded evidence."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from fixtures import legacy
from review import NativeTruth
from runner import read,read_gzip,digest

EXAMPLES={
    'cr02-local-pan-0':('correct_target','correct_other','geometry_error'),
    'cr02-together-0':('maintained_target','correct_target','correct_other'),
    'cr02-rotate-0':('correct_redundant','geometry_error'),
    'cr02-layered-0':('association_error','geometry_error','correct_other'),
    'cr02-relay-0':('maintained_target','correct_target','correct_other'),
    'cr02-hinge-0':('correct_target','correct_other','geometry_error'),
}
COLORS=('#ebbf25','#61dfe9')
W,H=320,180


def select(raw,graded,order):
    lookup={tuple(x['pts']):x for x in raw['comparisons']}
    for verdict in order:
        cases=[]
        for item in graded['comparisons']:
            if 'near' not in item['modes']:
                continue
            for index,row in enumerate(item['relations']['R4']):
                check=row['verdict']
                if check=='correct_target' and row['relation'].startswith('relative_position_maintained'):
                    check='maintained_target'
                if check==verdict:
                    score=sum(row.get('supported_points',[]))
                    cases.append((score,item,index,row))
        if cases:
            _,item,index,result=max(cases,key=lambda r:r[0])
            row=lookup[tuple(item['pts'])]
            return row,row['arms']['R4'][index],result
    return None


def arrow(draw,a,b,color,width):
    a,b=np.asarray(a),np.asarray(b)
    draw.line([tuple(a),tuple(b)],fill=color,width=width)
    vec=b-a
    length=np.linalg.norm(vec)
    if length<2:
        draw.ellipse([b[0]-2,b[1]-2,b[0]+2,b[1]+2],fill=color)
        return
    vec=vec/length
    perp=np.array([-vec[1],vec[0]])
    draw.polygon([tuple(b),tuple(b-7*vec+3*perp),tuple(b-7*vec-3*perp)],fill=color)


def example(root,out,case,order):
    raw=read_gzip(root/'runs/scale'/case/'comparison.json.gz')
    reviewed=read_gzip(root/'review/scale'/f'{case}.json.gz')
    hit=select(raw,reviewed,order)
    if hit is None:
        raise ValueError(f'No usable example for {case}')
    item,rel,assessment=hit
    rubric=read(root/'data/rubric'/f'{case}.json')
    source=root/'data/media'/case/'source.mp4'
    pixels=NativeTruth(source,rubric)
    frame_paths=[]
    overlay=Image.new('RGB',(2*W,H+87),'#202536')
    group_ids=rel['groups']
    coords=[item['groups']['coherent'][p] for p in group_ids]
    for k,pts in enumerate(item['pts']):
        raster=pixels.rasters[pixels.pts[pts]][...,::-1]
        png=out/f'{case}-pts-{pts}.png'
        Image.fromarray(raster).save(png)
        frame_paths.append({'file':png.name,'pts':pts,'png_sha256':digest(png),
                            'decoded_rgb_sha256':sha256(raster.tobytes()).hexdigest()})
        overlay.paste(Image.fromarray(raster),(W*k,0))
        draw=ImageDraw.Draw(overlay)
        center=np.array([k*W+(W-1)/2,(H-1)/2])
        draw.line([(center[0]-4,center[1]),(center[0]+4,center[1])],fill='white')
        draw.line([(center[0],center[1]-4),(center[0],center[1]+4)],fill='white')
        for g,color in zip(coords,COLORS,strict=True):
            xy=np.array(g['before'] if k==0 else g['after']) + [k*W,0]
            arrow(draw,center,xy,color,1)
            for q in g['points']:
                p=np.asarray(item['points'][str(q)][k]) + [k*W,0]
                draw.ellipse([p[0]-2.2,p[1]-2.2,p[0]+2.2,p[1]+2.2],outline=color,width=2)
            if k==1:
                start=np.asarray(g['before'])+[k*W,0]
                arrow(draw,start,xy,color,3)
        draw.text((k*W+9,H+5),f'PTS {pts}  ({raw["time_base"]})',fill='white')
    draw=ImageDraw.Draw(overlay)
    draw.text((10,H+29),f'{case}   {rel["relation"]}',fill='white')
    draw.text((10,H+47),f'Open review: {assessment["verdict"]}   Reference: {rel["reference"] or "unresolved"}',fill='white')
    draw.text((10,H+65),'Circles: matched points  |  thin lines: center vectors  |  arrows: raw image motion',fill='#c3c9d6')
    img=out/f'{case}-comparison.png'
    overlay.save(img)
    return {'case':case,'asset_id':raw['asset_id'],'time_base':raw['time_base'],'comparison_root':item['root'],
            'reference_state':item['reference']['status'],'measurement':rel,'independent_assessment':assessment,
            'native_frames':frame_paths,'annotated_overlay':img.name,'annotated_sha256':digest(img)}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--development-only',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[example(args.root,args.output,n,o) for n,o in EXAMPLES.items()
          if not args.development_only or n not in ('cr02-relay-0','cr02-hinge-0')]
    legacy.save(args.output/'index.json',rows)
    print(len(rows),'witness pairs',flush=True)
