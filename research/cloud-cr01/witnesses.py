"""Export native source witnesses plus original contact sheets and SHA receipts."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil

from PIL import Image

from evaluate import read
from fixture import probe, save
from relation import decode

EXAMPLES = {'pulse-00': (650, 700, 750), 'approach-00': (300, 1100, 2000),
            'together-00': (300, 1100, 2000), 'edge-01': (700, 750, 850), 'camera-00': (300, 1100, 2000)}


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index = {}
    for case, times in EXAMPLES.items():
        video = args.root/'media'/case/'source.mp4'
        stream, frames = probe(video)
        positions = {r['pts']:r['frame'] for r in frames}
        source = read(args.root/'rubric'/f'{case}.json')['asset_id']
        rasters = decode(video, stream, frames)
        index[case] = []
        for t in times:
            rgb = rasters[positions[t]][...,::-1]
            name = f'{case}-pts-{t}.png'
            dest = args.output/name
            Image.fromarray(rgb).save(dest)
            index[case].append({'pts':t,'time_base':stream['time_base'],'asset_id':source,'file':name,
                                'decoded_rgb_sha256':sha256(rgb.tobytes()).hexdigest(),
                                'png_sha256':sha256(dest.read_bytes()).hexdigest()})
        shutil.copyfile(args.root/'rubric'/f'{case}.png',args.output/f'{case}-review.png')
    save(args.output/'index.json',index)
