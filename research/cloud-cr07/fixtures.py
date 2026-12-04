"""Five withheld compositions with native VFR clocks on the CR-04 renderer."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from unittest.mock import patch

import cv2
import numpy as np

from common import HERE, dump, digest, origin_path, read
from pathlib import Path

spec = spec_from_file_location('cr04_recipe', HERE.parent / 'cloud-cr04' / 'fixtures.py')
base = module_from_spec(spec)
spec.loader.exec_module(base)

WINDOWS = {
    'single-transfer': [('before', .02, .22), ('together', .42, .61), ('after', .82, .99)],
    'staggered-transfer': [('before', .02, .22), ('split', .37, .47), ('after', .82, .99)],
    'double-settle': [('before', .03, .18), ('first-shift', .24, .34), ('rest', .39, .58),
                      ('second-shift', .66, .76), ('after', .82, .97)],
    'masked-return': [('before', .05, .24), ('no-visible-support', .39, .59), ('after', .75, .98)],
    'tiny-reversal': [('before', .02, .20), ('tiny-reversal', .475, .511), ('after', .78, .98)],
}


def placement(scene, t, variant):
    ramp, pulse = base.ramp, base.pulse
    a, b, c = np.array([[71., 78.], [137., 113.], [232., 91.]])
    tiny = 0.
    camera = np.zeros(2)
    if scene in ('single-transfer', 'staggered-transfer'):
        a += np.array([56, -11]) * ramp(t, .27, .51)
        b += np.array([56, -11]) * (ramp(t, .27, .51) if scene == 'single-transfer' else ramp(t, .46, .72))
    elif scene == 'double-settle':
        a += [48 * ramp(t, .2, .36), 0]
        c += [-66 * ramp(t, .62, .79), 19 * ramp(t, .62, .79)]
    elif scene == 'masked-return':
        a += [60 * pulse(t, .28, .39, .58, .71), 12 * pulse(t, .28, .39, .58, .71)]
    elif scene == 'tiny-reversal':
        camera = np.array([16, -7]) * pulse(t, .2, .37, .64, .79)
        c += [-35 * pulse(t, .24, .38, .61, .76), 14 * pulse(t, .24, .38, .61, .76)]
        tiny = 12 * pulse(t, .466, .481, .50, .515)
    return base.translation(*camera), (a, b, c, None, [100 + tiny, 151]), tiny


def render(recipe):
    frames, state, roles, events = base.render(recipe)
    if recipe['scene'] == 'masked-return':
        for i in roles['no-visible-support']:
            frames[i][:] = 104
            state[i]['affines'] = [None] * 6
            state[i]['visible_areas'] = [0] * 6
    return frames, state, roles, events


def generate(scratch, work):
    cv2.setNumThreads(1)
    root = work / 'new'
    tasks = []
    with patch.object(base, 'placement', placement), patch.dict(base.WINDOWS, WINDOWS), patch.object(
        base.legacy, 'frames', render
    ):
        for i, scene in enumerate(WINDOWS):
            name = f'cr07-h-{scene}'
            fast = scene == 'tiny-reversal'
            recipe = {'name': name, 'scene': scene, 'partition': 'holdout', 'variant': 0,
                      'fps': 20 if fast else 10, 'length': 151 if fast else 83, 'vfr': True,
                      'condition': 'clean', 'generator': 'cr07-complement-v1', 'seed': 71211 + max(0, i - 1) * 331}
            base.legacy.generate(root, recipe)
            path = origin_path(scratch, work, name)
            bound = read(root / 'rubric' / f'{name}.json')
            assert digest(path) == bound['sha256']
            tasks.append({'case': name, 'source': str(path), 'source_sha256': bound['sha256']})
    # The four-role fixture tests the complete two-step episode.
    path = root / 'rubric' / 'cr07-h-double-settle.json'
    document = read(path)
    document['combinations'] = [['before', 'first-shift', 'rest', 'second-shift', 'after']]
    dump(path, document)
    dump(root / 'holdout.json', [x['case'] for x in tasks])
    dump(root / 'holdout-tasks.json', tasks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scratch', type=Path)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    generate(args.scratch.resolve(), args.work.resolve())
