"""Render sealed observation tasks on CR-02 layers and CR-01's verified source clock."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cloud-cr02'))
from fixtures import legacy, make_texture, hom, translation

# Event windows are normalized phases on the source frame ordinal. The encoder
# independently maps them to actual PTS, including nonuniform clocks.
TEMPLATES = {
    'repeated': ('A', '几段相似的移动中，哪一段能看到橙色和青色纹理同步移动？'),
    'matched-joint': ('B', '首尾布局一样。中间是否出现可见的同步位移，随后回到原处？'),
    'matched-split': ('B', '首尾布局一样。中间能否找到两块纹理不同步的画面？'),
    'micro': ('C', '画面有明显的大变化。还能找到更小的局部变化及其前后参照吗？'),
    'parallax': ('D', '画面整体在移动，哪些局部变化与邻近纹理的变化不同？'),
    'relay': ('E', '几块纹理先后改变相对布局。可以找到前后两种不同的组合吗？'),
    'absorbed': ('F', '局部到达一个新位置后是否保持？请找出移动与保持的画面。'),
    'screen': ('G', '遮挡前后怎样核对局部布局？遮挡期间有哪些信息无法确定？'),
    'flash': ('H', '缓慢移动中有无很短的局部变化？什么前后画面能检查它？'),
    'boundary': ('I', '找出横跨较长视频的局部变化，观察其前后与中间画面。'),
    'negative': ('J', '是否能找到两块纹理同步位移？哪些画面能支持或限制判断？'),
    'independent': ('E', '几块纹理先后改变，能否区分开头、中间和最后的相对布局？'),
    'simple-static': ('control', '有哪些画面足以核对布局是否变化？'),
    'simple-approach': ('control', '从最少几个画面能看清一块纹理靠近另一块的过程？'),
}
HOLDOUT = ('repeated', 'matched-joint', 'matched-split', 'micro', 'parallax', 'relay',
           'screen', 'flash', 'boundary', 'negative', 'absorbed')
PAIRS = {'matched-joint', 'matched-split'}
WINDOWS = {
    'repeated': [('first', .18, .25), ('joint', .45, .52), ('separation', .70, .78)],
    'matched-joint': [('initial', .03, .10), ('joint', .42, .55), ('return', .91, .98)],
    'matched-split': [('initial', .03, .10), ('different', .42, .55), ('return', .91, .98)],
    'micro': [('earlier', .33, .40), ('small-change', .447, .476), ('later', .56, .64)],
    'parallax': [('before-pan', .06, .13), ('local-during-pan', .43, .54), ('after-pan', .84, .92)],
    'relay': [('approach', .22, .30), ('common-displacement', .49, .59), ('different-layout', .78, .86)],
    'absorbed': [('original-state', .08, .14), ('shift', .32, .40), ('held-state', .69, .79)],
    'screen': [('visible-before', .14, .21), ('hidden', .46, .54), ('visible-after', .74, .83)],
    'flash': [('before', .35, .45), ('transient', .505, .519), ('after', .56, .65)],
    'boundary': [('before-30s', .85, .89), ('straddling-30s', .925, .949), ('after-30s', .970, .99)],
    'negative': [('separate-first', .17, .28), ('separate-later', .65, .78)],
    'independent': [('first-layout', .22, .30), ('second-layout', .43, .56), ('third-layout', .70, .81)],
    'simple-static': [('start', 0, .15), ('end', .85, 1)],
    'simple-approach': [('before', .05, .16), ('approach', .42, .57), ('after', .84, .96)],
}
PINS = {
    'evidenweft': ['fb94fb0047e40420102c82f4ed447027de5c3df6', 'b041c76c49bf9dfe3843d4d4313446313c270641',
                   '679ed3eca910bb4d6278c6f260b3ef841b842dd9', '6966b1980f04a566a1e9aa407c7de8a61a8b273a',
                   '0d82df20b56cfb677b93774154954e7bf9ba3628'],
    'visureach': ['b049a43312c9ee799ba8263cfb1cd8ba1767e9db', 'b2b67c0a24263f37cc690bda3d4c479ade2ef77b',
                  '4b600cc0aa31244098024da4d2c570424f2acfec'],
    'prediloom': 'cade577f58047c4f9cd93b3f98828c6638b46af0',
}


def specs(split):
    scenes = TEMPLATES if split == 'development' else HOLDOUT
    for index, scene in enumerate(TEMPLATES):
        if scene not in scenes:
            continue
        variant = int(split == 'holdout')
        # Both counterfactuals use the identical texture and clock in each split.
        seed_index = 1 if scene in PAIRS else index
        fps = 20 if scene in ('flash', 'micro') else 10
        yield {'name': f'cr04-{split[0]}-{scene}', 'scene': scene, 'partition': split,
               'variant': variant, 'fps': fps, 'vfr': bool(variant), 'condition': 'clean',
               'length': 321 if scene == 'boundary' else (165 if fps == 20 else 88),
               'seed': 20400 + 37 * seed_index + 8101 * variant, 'generator': 'cr04-composite-v1'}


def ramp(t, a, b):
    return float(np.clip((t - a) / (b - a), 0, 1))


def pulse(t, a, b, c, d):
    return ramp(t, a, b) - ramp(t, c, d)


def placement(scene, t, variant):
    a, b, c = np.array([[73., 89.], [145., 96.], [234., 120.]])
    a[1] += 2 * variant
    c[1] -= 3 * variant
    camera = np.zeros(2)
    screen = None
    tiny = 0
    p = pulse(t, .20, .45, .61, .88)
    if scene == 'repeated':
        first = pulse(t, .08, .27, .31, .40)
        second = pulse(t, .37, .54, .62, .88)
        third = pulse(t, .63, .78, .80, .93)
        a += [51 * first + 39 * second - 22 * third, -12 * second]
        b += [39 * second + 21 * third, -12 * second]
        c += [-14 * first, -16 * third]
    elif scene in PAIRS:
        a += [45 * p, -17 * p]
        b += ([45 * p, -17 * p] if scene == 'matched-joint' else [-20 * p, 11 * p])
    elif scene == 'micro' or scene == 'flash':
        broad = pulse(t, .06, .26, .29, .40) + pulse(t, .63, .78, .83, .94)
        c += [-100 * broad, -41 * broad]
        if scene == 'micro':
            tiny = 7 * pulse(t, .42, .45, .474, .49)
        else:
            a += [35 * ramp(t, .10, .94), -7 * ramp(t, .10, .94)]
            tiny = 12 * float(.500 <= t <= .523)
    elif scene == 'parallax':
        camera = np.array([27, -9]) * ramp(t, .14, .91)
        a += [46 * p, 9 * p]
        b += [17 * ramp(t, .14, .91), 3 * p]
        c += [-16 * ramp(t, .14, .91), 0]
    elif scene == 'relay' or scene == 'independent':
        enter = ramp(t, .10, .32)
        move = ramp(t, .39, .61)
        depart = ramp(t, .65, .89)
        a += [41 * enter + 27 * move - 46 * depart, -18 * move]
        b += [27 * move + (0 if scene == 'relay' else 30 * enter), -18 * move]
        c += [-52 * depart, -20 * move]
    elif scene == 'absorbed':
        camera = np.array([17., -7.]) * ramp(t, .10, .90)
        a += [39 * ramp(t, .22, .46), 0]
        b += [11 * ramp(t, .09, .21), 0]
    elif scene == 'screen':
        a += [115 * ramp(t, .20, .80), 0]
        b += [0, 43]
        screen = [131, 91]
    elif scene == 'boundary':
        a += [60 * ramp(t, .892, .963), -20 * ramp(t, .91, .966)]
        b += [24 * ramp(t, .925, .970), -20 * ramp(t, .91, .966)]
        c += [-24 * pulse(t, .16, .42, .54, .72), -24 * pulse(t, .14, .40, .54, .72)]
    elif scene == 'negative':
        a += [46 * pulse(t, .08, .26, .30, .43), -13 * pulse(t, .09, .21, .31, .42)]
        b += [-26 * pulse(t, .56, .75, .80, .93), 17 * pulse(t, .58, .78, .82, .94)]
    elif scene == 'simple-approach':
        a += [45 * ramp(t, .21, .74), 0]
    return translation(*camera), (a, b, c, screen, [102 + tiny, 137]), tiny


def render(spec):
    width, height = legacy.W, legacy.H
    rng = np.random.default_rng(spec['seed'])
    background = make_texture(rng, width, height, (95, 116, 123))
    sizes = [(40, 36), (39, 37), (56, 39), (62, 66), (10, 9)]
    colors = [(211, 112, 25), (37, 174, 202), (84, 183, 75), (154, 91, 142), (225, 218, 38)]
    sprites = [make_texture(rng, w, h, color) for (w, h), color in zip(sizes, colors, strict=True)]
    if spec['scene'] == 'screen':
        sprites[1] = sprites[0].copy()
    count = spec['length']
    roles = {role: [] for role, _, _ in WINDOWS[spec['scene']]}
    pixels, truth = [], []
    for i in range(count):
        phase = i / (count - 1)
        bg, positions, tiny = placement(spec['scene'], phase, spec['variant'])
        canvas = cv2.warpAffine(background, bg, (width, height), borderMode=cv2.BORDER_REFLECT)
        owners = np.zeros((height, width), np.uint8)
        affines = [bg.tolist()]
        for j, (position, sprite) in enumerate(zip(positions, sprites, strict=True), 1):
            if position is None:
                affines.append(None)
                continue
            h, w = sprite.shape[:2]
            origin = np.rint(np.asarray(position) - [w // 2, h // 2])
            affine = (hom(bg) @ hom(translation(*origin)))[:2]
            affines.append(affine.tolist())
            warped = cv2.warpAffine(sprite, affine, (width, height))
            mask = cv2.warpAffine(np.ones((h, w), np.uint8), affine, (width, height),
                                  flags=cv2.INTER_NEAREST).astype(bool)
            canvas[mask] = warped[mask]
            owners[mask] = j
        for role, start, end in WINDOWS[spec['scene']]:
            # "hidden" is a missing-observation witness only when amber is fully covered.
            if start <= phase <= end and (role != 'hidden' or not np.any(owners == 1)):
                roles[role].append(i)
        truth.append({'affines': affines, 'visible_areas': np.bincount(owners.ravel(), minlength=6).tolist(),
                      'tiny_offset': tiny})
        pixels.append(canvas)
    assert all(roles.values()), (spec['name'], roles)
    return np.stack(pixels), truth, roles, tuple(roles)[1:-1]


def seal():
    files = ('fixtures.py', 'method.json')
    return {'versions': PINS,
            'sealed': {name: sha256((HERE / name).read_bytes()).hexdigest() for name in files},
            'cohorts': {split: list(specs(split)) for split in ('development', 'holdout')}}


def generate(root, split):
    expected = json.loads((HERE / 'evaluation-lock.json').read_text())
    if seal() != expected:
        raise ValueError('Evaluation lock does not match recipes and cohorts')
    cv2.setNumThreads(1)
    tasks = []
    with patch.object(legacy, 'frames', render):
        for spec in specs(split):
            legacy.generate(root, spec)
            case = spec['name']
            rubric = json.loads((root / 'rubric' / f'{case}.json').read_text())
            family, question = TEMPLATES[spec['scene']]
            tasks.append({'case': case, 'family': family, 'question': question,
                          'source_sha256': rubric['sha256'], 'source': str(root / 'media' / case / 'source.mp4')})
            print(case, len(rubric['frames']), rubric['sha256'], flush=True)
    legacy.save(root / f'{split}.json', [row['case'] for row in tasks])
    legacy.save(root / f'{split}-tasks.json', tasks)
    left, right = [next(r for r in tasks if r['case'].endswith(scene)) for scene in sorted(PAIRS)]
    select = lambda row: json.loads((root / 'rubric' / (row['case'] + '.json')).read_text())
    a, b = select(left), select(right)
    first, last = [a['frames'][i]['pts'] for i in (0, -1)]
    # Generate pixel equality also at the exact initial/final native source addresses.
    rasters = [render(row['spec'])[0] for row in (a, b)]
    assert [r['pts'] for r in a['frames']] == [r['pts'] for r in b['frames']]
    assert all(np.array_equal(rasters[0][i], rasters[1][i]) for i in (0, -1))
    assert not np.array_equal(rasters[0][len(rasters[0]) // 2], rasters[1][len(rasters[1]) // 2])
    legacy.save(root / f'{split}-counterfactual.json', {
        'source_sha256': [a['sha256'], b['sha256']], 'equal_native_endpoints': [first, last],
        'endpoint_rgb_sha256': [sha256(rasters[0][i].tobytes()).hexdigest() for i in (0, -1)],
        'different_middle_pts': a['frames'][len(rasters[0]) // 2]['pts']})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('split', choices=('development', 'holdout'))
    args = cli.parse_args()
    generate(args.root.resolve(), args.split)
