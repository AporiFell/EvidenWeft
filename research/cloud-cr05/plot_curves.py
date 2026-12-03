"""Draw exact per-case role-coverage curves for three optional catalogue views."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from replay import HERE, read

COLORS = {'time':'#345b9c','temporal_ranges':'#00816c','combined':'#b45724'}
BUDGETS = (4,8,12)


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf',size)
    except OSError:
        return ImageFont.load_default(size=size)


def plot(path):
    cases=read(path/'scores.json.gz')
    columns=4
    cell_w, cell_h=338,177
    top=81
    image=Image.new('RGB',(columns*cell_w+36,top+((len(cases)+columns-1)//columns)*cell_h+34),'#f7f8fa')
    draw=ImageDraw.Draw(image)
    draw.text((24,12),'Observation roles by original images read',font=font(23),fill='#192333')
    draw.text((24,43),'Per video, exact native PTS  ·  E = exposed  ·  H = independently generated holdout',
              font=font(13),fill='#526070')
    for i,(series,color) in enumerate(COLORS.items()):
        x=760+170*i
        draw.line((x,50,x+17,50),fill=color,width=3)
        draw.text((x+22,41), {'time':'Time','temporal_ranges':'Time partitions','combined':'Combined'}[series],
                  font=font(12),fill='#192333')
    maximum=max(len(row['roles']) for row in cases)
    for i,row in enumerate(cases):
        col,j=i%columns,i//columns
        left=18+col*cell_w
        y=top+j*cell_h
        border='#d1dde4' if row['cohort']=='holdout' else '#e0e4ea'
        draw.rounded_rectangle((left,y,left+cell_w-10,y+cell_h-9),radius=8,fill='white',outline=border)
        prefix='H' if row['cohort']=='holdout' else 'E'
        draw.text((left+13,y+11),f"{prefix}  {row['case']}",font=font(14),fill='#192333')
        x0,x1=left+46,left+cell_w-37
        y0,y1=y+134,y+39
        for n in range(maximum+1):
            py=round(y0-(y0-y1)*n/maximum)
            draw.line((x0,py,x1,py),fill='#e0e4ea')
            draw.text((left+22,py-7),str(n),font=font(11),fill='#526070')
        for j,n in enumerate(BUDGETS):
            px=round(x0+(x1-x0)*j/(len(BUDGETS)-1))
            draw.text((px-5,y0+7),str(n),font=font(11),fill='#526070')
        for label,color in COLORS.items():
            values=row['organization'][label]
            points=[(round(x0+(x1-x0)*j/(len(BUDGETS)-1)),round(y0-(y0-y1)*len(values[str(n)]['roles'])/maximum))
                    for j,n in enumerate(BUDGETS) if str(n) in values]
            if len(points)>1:
                draw.line(points,fill=color,width=2)
            for x,h in points:
                draw.ellipse((x-3,h-3,x+3,h+3),fill=color)
    image.save(path/'coverage-curves.png',optimize=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',nargs='?',type=Path,default=HERE/'results')
    plot(p.parse_args().path)
