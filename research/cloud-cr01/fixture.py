"""Synthetic video and sealed rubric. No runtime imports."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

VERSION = 1
W, H = 320, 180
TEMPLATES = (
    'pulse', 'gradual', 'repeat', 'boundary', 'edge', 'thin', 'speckled', 'split',
    'approach', 'depart', 'together', 'pass', 'occlude', 'camera', 'parallax', 'quiet',
)
DEVELOPMENT = 12
HOLDOUT = ('split', 'parallax')
VARIANTS = 15


def save(path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def cases():
    for scene in TEMPLATES:
        for variant in range(VARIANTS):
            if scene in HOLDOUT or variant >= DEVELOPMENT:
                partition = 'holdout'
            elif variant >= 9:
                partition = 'regression'
            else:
                partition = 'development'
            rate = (20, 20, 25, 10, 20)[variant % 5]
            yield {
                'name': f'{scene}-{variant:02d}', 'scene': scene, 'variant': variant,
                'partition': partition, 'seed': 15000 + TEMPLATES.index(scene) * 100 + variant // 3,
                'fps': rate, 'vfr': variant in (4, 8, 14), 'duration': (1, 2, 3, 5)[variant % 4],
                'size': (6, 13, 26)[(variant // 2) % 3], 'condition': (
                    'clean', 'phase', 'static_tail', 'contrast', 'noise', 'blur',
                    'brightness', 'clean', 'compressed', 'motion_tail', 'low_texture',
                    'clean', 'repeated_texture', 'rotate', 'zoom'
                )[variant],
            }


def frames(spec):
    scene, variant, fps = (spec[key] for key in ('scene', 'variant', 'fps'))
    relation = scene in ('approach', 'depart', 'together', 'pass', 'occlude', 'camera', 'parallax')
    left = 19 if relation else 14
    if scene == 'boundary':
        left = 30 * fps - 1
    if spec['condition'] == 'phase':
        left += 1
    length = 49 if relation else max(31, left + 12)
    if spec['condition'] in ('static_tail', 'motion_tail'):
        length += 12
    rng = np.random.default_rng(spec['seed'])
    base = rng.integers(48, 175, (H, W, 1), dtype=np.uint8)
    base = cv2.cvtColor(cv2.GaussianBlur(base, (5, 5), 1.1), cv2.COLOR_GRAY2RGB)
    if spec['condition'] == 'low_texture':
        base[:] = 115
    else:
        for _ in range(130):
            x, y = rng.integers([0, 0], [W, H])
            cv2.circle(base, (int(x), int(y)), int(rng.integers(2, 9)),
                       tuple(map(int, rng.integers(45, 178, 3))), -1)
    if spec['condition'] == 'repeated_texture':
        base = np.tile(base[:30, :40], (6, 8, 1))
    size = spec['size']
    target = (2 if scene == 'edge' else 196, 104, size, size)
    if scene == 'thin':
        target = (196, 104, 44, 2)
    if scene == 'speckled':
        target = (196, 104, 23, 23)
    if relation:
        target = (194, 96, 24, 24)
    # Single-factor controls reuse appearance and clock, including the relation midpoint.
    control = variant in (3, 7, 11, 13)
    event = list(range(left, left + spec['duration']))
    if scene == 'repeat':
        event += [left + 6, left + 7, left + 9]
    if scene == 'quiet':
        event = []
    rows, states = [], []
    for i in range(length):
        frame = base.copy()
        x, y, w, h = target
        actor = None
        shift = 0
        progress = int(round(104 * min(1, max(0, (i - 6) / 16))))
        active = i in event
        if scene == 'gradual':
            active = left <= i <= left + 8
        if relation:
            x += progress if scene == 'together' else 0
            ax = 66 + progress
            if scene == 'depart':
                ax = 170 - progress
            elif scene == 'together':
                ax = x - 41
            elif scene in ('pass', 'occlude'):
                ax = 83 + int(round(175 * min(1, max(0, (i - 6) / 26))))
            elif scene in ('camera', 'parallax'):
                ax = 148
                shift = progress // 7
                if scene == 'parallax':
                    ax -= shift // 2
            if control:
                ax = 66
            ay = y if scene == 'occlude' else y - (21 if scene == 'pass' else 0)
            actor = [ax + shift, ay, 24, 24]
            active = scene in ('approach', 'depart') and variant % 3 != 1 and i >= 23
            frame[y:y+h, x:x+w] = (202, 82, 27) if not active else (232, 204, 28)
            frame[y+4:y+h:5, x+3:x+w:6] = (248, 222, 187)
            frame[ay:ay+24, ax:ax+24] = (27, 180, 224)
            frame[ay+3:ay+24:5, ax+3:ax+24:6] = (170, 248, 245)
        elif active and not control:
            value = 50 + (i-left) * 21 if scene == 'gradual' else 244
            if scene == 'speckled':
                for dx, dy in ((0, 0), (18, 0), (9, 11), (0, 18), (18, 18)):
                    frame[y+dy:y+dy+3, x+dx:x+dx+3] = (value, 25, 65)
            else:
                frame[y:y+h, x:x+w] = (value, 25, 65)
                if scene == 'split':
                    frame[y-38:y-32, x-85:x-78] = (value, 25, 65)
        if spec['condition'] == 'motion_tail' and i >= length - 12:
            frame[:65] = np.roll(base[:65], 13 * i, axis=1)
        if shift:
            frame = np.roll(frame, shift, axis=1)
        if spec['condition'] == 'contrast' and i >= left:
            frame = cv2.convertScaleAbs(frame, alpha=1.16)
        if spec['condition'] == 'brightness' and i >= left:
            frame = cv2.add(frame, (25, 25, 25, 0))
        if spec['condition'] == 'blur':
            frame = cv2.GaussianBlur(frame, (7, 7), 1.8)
        if spec['condition'] == 'noise':
            noise = rng.integers(-8, 9, frame.shape, dtype=np.int16)
            frame = np.uint8(np.clip(frame.astype(np.int16) + noise, 0, 255))
        warp = None
        if spec['condition'] in ('rotate', 'zoom'):
            warp = cv2.getRotationMatrix2D((W / 2, H / 2), i / 8 if spec['condition'] == 'rotate' else 0,
                                           1 + i / 450 if spec['condition'] == 'zoom' else 1)
            frame = cv2.warpAffine(frame, warp, (W, H), borderMode=cv2.BORDER_REFLECT)
        target_box = [x + shift, y, w, h]
        overlap = (0 if actor is None else
            max(0, min(actor[0]+24, target_box[0]+w)-max(actor[0], target_box[0])) *
            max(0, min(actor[1]+24, y+h)-max(actor[1], y)))
        states.append({'target_xywh_before_affine': target_box, 'actor_xywh_before_affine': actor,
                       'affine': warp.tolist() if warp is not None else None,
                       'visible_target_fraction': 1 - overlap / (w * h),
                       'target_color_changed': bool(active and (relation or not control)),
                       'image_overlap_before_affine': overlap})
        rows.append(frame)
    if relation:
        roles = {'early': [4, 5, 6], 'middle': [20, 21, 22], 'late': [39, 40, 41]}
        if scene == 'occlude' and not control:
            roles['overlap'] = [i for i, state in enumerate(states) if state['image_overlap_before_affine'] > 200]
        emissions = ('middle',)
    elif event and not control:
        hits = [i for i, state in enumerate(states) if state['target_color_changed']]
        roles = {'before': [left-2, left-1], 'change': hits, 'after': [hits[-1]+1, hits[-1]+2]}
        emissions = ('change',)
    else:
        roles = {}
        emissions = ()
    return np.stack(rows), states, roles, emissions


def probe(video):
    doc = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames', '-show_streams',
        '-show_entries', 'frame=pts,best_effort_timestamp,duration_time,pkt_duration_time:stream=time_base,width,height',
        '-of', 'json', str(video)]))
    stream, = doc['streams']
    factor = Fraction(stream['time_base'])
    rows = [{'frame': i, 'pts': f['pts'], 'seconds': float(f['pts'] * factor)}
            for i, f in enumerate(doc['frames']) if f['pts'] == f['best_effort_timestamp']]
    if not rows or len(rows) != len(doc['frames']) or any(a['pts'] >= b['pts'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Non-monotonic or missing decoded source timestamps')
    return stream, rows


def generate(root, spec):
    name = spec['name']
    media = root / 'media' / name
    rubric = root / 'rubric' / f'{name}.json'
    for folder in (media, rubric.parent):
        folder.mkdir(parents=True, exist_ok=True)
    video = media / 'source.mp4'
    if rubric.exists() and video.exists():
        previous = json.loads(rubric.read_text())
        if previous['spec'] == spec and previous['version'] == VERSION and previous['sha256'] == sha256(video.read_bytes()).hexdigest():
            return
    data, states, roles, emissions = frames(spec)
    fps = spec['fps']
    clock = f'N*{1000//fps}' + ('+7*mod(N,3)' if spec['vfr'] else '')
    encoded = media / 'pending.mp4'
    compression = spec['condition'] == 'compressed'
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24',
           '-video_size', f'{W}x{H}', '-framerate', str(fps), '-i', 'pipe:0', '-an',
           '-vf', f"settb=1/1000,setpts='{clock}'", '-fps_mode', 'passthrough',
           '-enc_time_base', '1:1000', '-threads', '1', '-c:v',
           'libx264' if compression else 'libx264rgb', '-preset', 'ultrafast',
           '-crf', '31' if compression else '0', '-bf', '0',
           '-bsf:v', f'setts=duration={1000//fps}', '-video_track_timescale', '1000', str(encoded)]
    subprocess.run(cmd, input=data.tobytes(), check=True)
    encoded.replace(video)
    stream, rows = probe(video)
    expected = [i * (1000 // fps) + (7 * (i % 3) if spec['vfr'] else 0) for i in range(len(data))]
    if [r['pts'] * Fraction(stream['time_base']) * 1000 for r in rows] != expected:
        raise ValueError(f'Encoded timeline mismatch in {name}')
    decoded = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(video),
                                      '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24',
                                      '-f', 'rawvideo', '-'])
    pixels = np.frombuffer(decoded, np.uint8).reshape(data.shape)
    if not compression:
        np.testing.assert_array_equal(data, pixels)
    witnesses = sorted({i for indices in roles.values() for i in (indices[0], indices[-1])})
    if not witnesses:
        witnesses = [0, len(rows) // 2, len(rows) - 1]
    canvas = Image.new('RGB', (W * 3, (H + 24) * ((len(witnesses) + 2) // 3)), '#15191f')
    draw = ImageDraw.Draw(canvas)
    for j, i in enumerate(witnesses):
        col, row = (j % 3) * W, (j // 3) * (H + 24)
        canvas.paste(Image.fromarray(pixels[i]), (col, row))
        labels = '/'.join(key for key, ids in roles.items() if i in ids)
        draw.text((col+5, row+H+3), f'{labels}  frame {i}  PTS {rows[i]["pts"]}', fill='white')
    canvas.save(rubric.with_suffix('.png'))
    p_roles = {key: [rows[i]['pts'] for i in indices] for key, indices in roles.items()}
    order = list(roles)
    groups = [order[:3]] if len(order) >= 3 else []
    if 'overlap' in roles:
        groups.append(['early', 'overlap', 'late'])
    digest = sha256(video.read_bytes()).hexdigest()
    save(rubric, {'version': VERSION, 'asset_id': f'ew-{digest}', 'sha256': digest, 'spec': spec,
                  'stream': stream, 'frames': [r | state for r, state in zip(rows, states)],
                  'roles': p_roles, 'combinations': groups, 'event_roles': emissions,
                  'review_frame_pts': [rows[i]['pts'] for i in witnesses],
                  'review_rgb_sha256': {rows[i]['pts']: sha256(pixels[i].tobytes()).hexdigest() for i in witnesses}})


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('--suite', choices=['pilot', 'development', 'regression', 'holdout', 'all'], default='pilot')
    args = cli.parse_args()
    rows = list(cases())
    if args.suite == 'pilot':
        rows = [r for r in rows if r['partition'] == 'development' and
                (r['variant'] == 0 or r['variant'] == 1 and r['scene'] != 'boundary' or
                 r['variant'] == 4 and r['scene'] == 'pulse')]
        # Keep both 30 s boundary runs out of the first pilot.
        rows = [r for r in rows if r['scene'] != 'boundary'][:24]
    elif args.suite != 'all':
        rows = [r for r in rows if r['partition'] == args.suite]
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda spec: generate(args.root.resolve(), spec), rows))
    save(args.root / f'{args.suite}.json', [r['name'] for r in rows])
    print(args.suite, len(rows), flush=True)


if __name__ == '__main__':
    main()
