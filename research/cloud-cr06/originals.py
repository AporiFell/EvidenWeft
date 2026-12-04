"""Explicitly read chosen native originals and verify decoded pixels against the frozen run."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cv2
from PIL import Image

from analysis import load_rubrics, ARMS
from reference import read, dump, digest, source_frames

WITNESS_CASES={'cr04-d-micro','cr04-d-boundary','cr04-h-screen','cr04-d-parallax',
               'cr06-h-flat-interruption','cr06-h-pan-offset','cr06-h-repeat-distractor','cr06-h-step-band'}


def packet(video,scores,measure,rubric,witness_dir):
    start=perf_counter()
    assert digest(video)==scores['sha256']
    frames,stream=source_frames(video,lambda _: {})
    assert stream['time_base']==scores['time_base']
    lookup={f['pts']:f for f in frames}
    arms={m:scores['matched'][m]['selected'] for m in ARMS}
    explicit=sorted({p for arm in arms.values() for p in arm})
    operands=measure['native']
    extras={}
    if scores['case'] in WITNESS_CASES:
        anchor=next((p for p in arms['S4'] if p not in arms['S0']),arms['S4'][0])
        extras[anchor]='weighted_selection'
        extras[arms['direct'][0]]='direct_baseline'
        failure=[p for p in measure['clock'] if operands[str(p)]['properties']['D2']['value'] is None]
        if failure:
            extras[failure[len(failure)//2]]='unknown_registration_or_support'
        positive=[p for p in arms['S5'] if any(p in v for v in rubric['roles'].values())]
        if positive:
            extras[positive[0]]='matched_observation_role'
        if scores['case']=='cr06-h-flat-interruption':
            p=rubric['roles']['missing-visual-support'][len(rubric['roles']['missing-visual-support'])//2]
            extras[p]='known_no_visible_support_control'
    records={}
    for p in sorted(set(explicit)|set(extras)):
        frame=lookup[p]
        assert frame['rgb_sha256']==operands[str(p)]['rgb_sha256']
        native_image=Image.fromarray(cv2.cvtColor(frame['rgb'],cv2.COLOR_BGR2RGB))
        png=BytesIO()
        native_image.save(png,format='PNG')
        data=png.getvalue()
        records[p]={'source_frame':frame['source_frame'],'pixel_sha256':frame['rgb_sha256'],'png_sha256':sha256(data).hexdigest(),
                    'bytes':len(data),'within_matched_union':p in explicit}
        if p in extras:
            file=witness_dir/scores['case']/f'{p}.png'
            file.parent.mkdir(parents=True,exist_ok=True)
            file.write_bytes(data)
            records[p]['witness']={'purpose':extras[p],'file':str(file.relative_to(witness_dir.parent)),
                                  'roles':[r for r,v in rubric['roles'].items() if p in v]}
    assert len({len(a) for a in arms.values()})==1
    return {'sha256':scores['sha256'],'time_base':scores['time_base'],'width':stream['width'],'height':stream['height'],
            'rank_requests':arms,'explicit_native_originals':records,'unique_matched_addresses':len(explicit),
            'source_raster_count':len(frames),'native_image_reads':len(records),'automatic_metadata_attachments':0,
            'local_explicit_png_materialization_seconds':perf_counter()-start}


def main(scratch,work):
    rubrics=load_rubrics(scratch,work)
    for f in sorted((work/'scored').glob('*.json.gz')):
        result=read(f)
        case=result['case']
        rubric=rubrics[case]
        video=rubric.parents[1]/'media'/case/'source.mp4'
        measure=read(work/'measurements'/f.name)
        result=packet(video,result,measure,read(rubric),work/'witnesses')
        dump(work/'originals'/f.name,result)
        print(case,result['unique_matched_addresses'],'explicit native originals',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scratch',type=Path)
    cli.add_argument('work',type=Path)
    a=cli.parse_args()
    main(a.scratch.resolve(),a.work.resolve())
