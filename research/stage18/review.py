"""Prepare fixed source-pixel contact sheets from open candidate output."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from candidate import digest, read, write


def record(item, row, arm):
    if arm == 'R0':
        positions = [row['before'],row['after']]
        label = row['change']
        root = item['R0']['root']
    else:
        positions = row['geometry']['positions']
        label = row['relation']
        root = item['root']
    return {'arm':arm,'pts':item['pts'],'frames':item['frame_indices'],'roots':[root],
            'positions':positions,'class':label,'reference':row.get('local_reference') or row.get('reference')}


def choose(case):
    with gzip.open(case/'measurements.json.gz','rt',encoding='utf8') as stream:
        doc = json.load(stream)
    items = doc['comparisons']
    near = [r for r in items if 'near' in r['modes']]
    schedules = [
        ('R0',[(item,r) for item in near for r in item.get('R0',{}).get('measurements',[])]),
        ('R3',[(item,r) for item in near for r in item['arms'].get('R3',[])]),
        ('R4',[(item,r) for item in near for r in item['arms'].get('R4',[]) if r.get('reference')]),
    ]
    output = []
    for arm, proposals in schedules:
        # Stable temporal midpoint among detected routes, never keyed to independent rubric.
        if proposals:
            item,row = proposals[len(proposals)//2]
            output.append(record(item,row,arm))
    for arm,ch in sorted(doc['evolution'].items(),reverse=True):
        choices = ch['chains']
        if not choices:
            continue
        opts = sorted(choices,key=lambda r:(r['pts'],r['keys']))
        row = opts[len(opts)//2]
        pts = row['pts']
        roots = {p['pts']:p['source_frame'] for p in read(case/'manifest.json')['pool']}
        steps = row['paths']
        first = [[p[0] for p in group] for group in steps[0]]
        middle = [[p[-1] for p in group] for group in steps[0]]
        last = [[p[-1] for p in group] for group in steps[-1]]
        def center(group):
            return [sum(p[d] for p in group)/len(group) for d in (0,1)]
        output.append({'arm':'E-'+arm,'pts':pts,'frames':[roots[p] for p in pts],
                       'roots':row['roots'],'positions':[[center(g) for g in groups] for groups in (first,middle,last)],
                       'class':' → '.join(row['states']),'reference':None})
        break
    return output, doc['grid_size']


def native_images(source, frames, folder):
    with TemporaryDirectory() as tmp:
        concat = Path(tmp)/'filter.txt'
        expr = '+'.join(f'eq(n,{n})' for n in frames)
        concat.write_text(f"select='{expr}'",encoding='ascii')
        cmd = ['ffmpeg','-v','error','-xerror','-threads','1','-noautorotate','-i',str(source),'-map','0:v:0',
               '-/filter:v',str(concat),'-fps_mode','passthrough','-compression_level','3','-start_number','0',
               str(folder/'%05d.png')]
        subprocess.run(cmd,check=True)
    paths = sorted(folder.glob('*.png'))
    assert len(paths)==len(frames)
    return dict(zip(frames,paths,strict=True))


def sheet(case, out):
    proposals, grid = choose(case)
    frame_numbers = sorted({f for row in proposals for f in row['frames']})
    manifest = read(case/'manifest.json')
    source = Path(manifest['video_path'])
    assert digest(source)==manifest['video_sha256']
    out.mkdir(parents=True)
    images = native_images(source,frame_numbers,out) if frame_numbers else {}
    canvas = Image.new('RGB',(1080,245*max(1,len(proposals))), '#20242a')
    draw = ImageDraw.Draw(canvas)
    for i,row in enumerate(proposals):
        y = i*245
        draw.text((8,y+7),f"{case.name}: {row['arm']} / {row['class']}",fill='white')
        for j,(n,p,xy) in enumerate(zip(row['frames'],row['pts'],row['positions'],strict=True)):
            with Image.open(images[n]) as image:
                image.thumbnail((350,196))
                x = 360*j+5
                canvas.paste(image,(x,y+24))
                draw.text((x,y+222),f'PTS {p}  |  {n}',fill='white')
                points = [(x+(a+.5)*image.width/grid[0]-.5,y+24+(b+.5)*image.height/grid[1]-.5) for a,b in xy]
                draw.line(points,fill='#ffd23f',width=1)
                for (u,v),color in zip(points,('#04ccf9','#ff9270'),strict=True):
                    draw.ellipse((u-4,v-4,u+4,v+4),outline=color,width=2)
        row['image_sha256'] = [digest(images[n]) for n in row['frames']]
    canvas.save(out/'observations.png')
    write(out/'witnesses.json',{'source':manifest['video_sha256'],'time_base':manifest['time_base'],'rows':proposals})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('cases',type=Path,nargs='+')
    args=parser.parse_args()
    for data in args.cases:
        sheet(data,args.out/data.name)
