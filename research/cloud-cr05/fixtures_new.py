"""Small CR-05 held-out compositions rendered on the existing CR-04 layers."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
source = spec_from_file_location('cr04_fixture_recipe', HERE.parent / 'cloud-cr04' / 'fixtures.py')
parent = module_from_spec(source)
source.loader.exec_module(parent)

RECIPES = {
    'handover-a': ('中间阶段，哪些纹理先改变相对位置，之后又回到原来布局？',
                   [('baseline', .02, .12), ('first-excursion', .30, .44), ('second-excursion', .61, .76), ('return', .89, .99)]),
    'handover-b': ('如果只看首尾会漏掉什么？请寻找中间两种不同的可见布局。',
                   [('baseline', .02, .12), ('first-excursion', .30, .44), ('second-excursion', .61, .76), ('return', .89, .99)]),
    'crossed-pulses': ('两侧变化的持续时间相同吗？请找出可以对照的原图。',
                       [('baseline', .07, .15), ('brief', .351, .377), ('persistent', .62, .80)]),
    'emergence': ('中间阶段缺少哪些可见支持？出现前后能核对什么？',
                  [('visible-before', .10, .19), ('hidden', .49, .53), ('visible-after', .76, .87)]),
    'limit-then-shift': ('什么阶段整幅图位移？另一处局部纹理何时偏离邻域？',
                         [('held', .03, .13), ('pan', .29, .40), ('small-shift', .60, .65), ('after', .84, .95)]),
    'switchback': ('沿同一可见局部找前后互补证据，比较两个不同方向的移动。',
                   [('initial', .05, .16), ('first-direction', .31, .43), ('second-direction', .61, .72), ('settled', .85, .96)]),
}
PAIRS = ('handover-a', 'handover-b')


def specs():
    for i, scene in enumerate(RECIPES):
        fast = scene in ('crossed-pulses', 'limit-then-shift')
        yield dict(name=f'cr05-h-{scene}', scene=scene, partition='holdout', variant=i % 2 if scene not in PAIRS else 0,
                   fps=20 if fast else 10, vfr=True, length=141 if fast else 81, condition='clean',
                   generator='cr05-composition', seed=85100 + 139 * (0 if scene in PAIRS else i))


def placement(scene, t, variant):
    ramp, pulse = parent.ramp, parent.pulse
    a, b, c = np.array([[73., 89.], [148., 96.], [232., 119.]])
    a[1] += variant * 3
    camera = [0, 0]
    screen, tiny = None, 0
    left, right = pulse(t, .15, .36, .42, .54), pulse(t, .45, .67, .75, .88)
    if scene in PAIRS:
        a += [43 * left - 22 * right, -19 * right]
        b += [29 * right, -15 * right] if scene == PAIRS[0] else [28 * left + 29 * right, 12 * left - 15 * right]
        c += [-43 * right, -12 * left]
    elif scene == 'crossed-pulses':
        a += [41 * left, -11 * left]
        c += [-39 * ramp(t, .46, .65), 0]
        tiny = 11 * pulse(t, .335, .352, .377, .39)
    elif scene == 'emergence':
        a += [116 * ramp(t, .20, .80), 0]
        b += [0, 46]
        screen = [132, 90]
        c += [-21 * right, 0]
    elif scene == 'limit-then-shift':
        camera = [28 * ramp(t, .18, .49), -14 * ramp(t, .18, .49)]
        a += [-10 * left, -4 * left]
        c += [-13 * right, 9 * right]
        tiny = 12 * pulse(t, .55, .60, .66, .70)
    else:
        a += [52 * ramp(t, .19, .42) - 36 * ramp(t, .48, .74), 9 * left]
        c += [-49 * pulse(t, .27, .48, .55, .85), -16 * right]
    return parent.translation(*camera), (a, b, c, screen, [102 + tiny, 137]), tiny


def generate(root):
    cv2.setNumThreads(1)
    tasks, witnesses = [], {}
    for spec in specs():
        case = spec['name']
        scene = spec['scene']
        text, windows = RECIPES[scene]
        with patch.object(parent, 'placement', placement), patch.dict(parent.WINDOWS, {scene: windows}), \
                 patch.object(parent.legacy, 'frames', parent.render):
            parent.legacy.generate(root, spec)
            if scene in PAIRS:
                data, *_ = parent.render(spec)
                witnesses[scene] = [sha256(data[i].tobytes()).hexdigest() for i in (0, len(data) // 2, -1)]
        rubric = root / 'rubric' / f'{case}.json'
        model = parent.json.loads(rubric.read_text())
        if len(windows) == 4:
            model['combinations'] = [[r for r, _, _ in windows]]
            parent.legacy.save(rubric, model)
        tasks.append({'case': case, 'question': text, 'source_sha256': model['sha256'],
                      'source': str(root / 'media' / case / 'source.mp4')})
    left, right = (witnesses[x] for x in PAIRS)
    assert (left[0], left[-1]) == (right[0], right[-1]) and left[1] != right[1]
    parent.legacy.save(root / 'holdout.json', [x['case'] for x in tasks])
    parent.legacy.save(root / 'holdout-tasks.json', tasks)
    parent.legacy.save(root / 'counterfactual-cr05.json', witnesses)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    generate(parser.parse_args().root.resolve())
