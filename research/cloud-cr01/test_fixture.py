"""Independent FFprobe/FFmpeg and expected pixel constraints."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fixture import cases, generate, probe
from relation import decode, fit_point_support


class FixtureTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = {s['name']: s for s in cases()}

    def open(self, name):
        generate(self.root, self.spec[name])
        video = self.root / 'media' / name / 'source.mp4'
        spec = json.loads((self.root / 'rubric' / f'{name}.json').read_text())
        clock, points = probe(video)
        rgb = decode(video, clock, points)[..., ::-1]
        self.assertEqual(hashlib.sha256(video.read_bytes()).hexdigest(), spec['sha256'])
        for pts, digest in spec['review_rgb_sha256'].items():
            j = next(i for i, p in enumerate(points) if p['pts'] == int(pts))
            self.assertEqual(hashlib.sha256(rgb[j].tobytes()).hexdigest(), digest)
        return video, points, rgb, spec

    def test_single_frame_pulse_and_native_clock(self):
        video, clock, rgb, spec = self.open('pulse-00')
        self.assertEqual([r['pts'] for r in clock], list(range(0, 1550, 50)))
        self.assertEqual(spec['roles']['change'], [700])
        self.assertEqual(rgb[14, 106, 198].tolist(), [244, 25, 65])
        np.testing.assert_array_equal(rgb[13], rgb[15])
        self.assertEqual(int(np.any(rgb[13] != rgb[14], axis=2).sum()), 36)
        previous = video.read_bytes()
        video.unlink()
        generate(self.root, self.spec['pulse-00'])
        self.assertEqual(previous, video.read_bytes())

    def test_variable_clock_retains_every_frame(self):
        _, clock, _, _ = self.open('pulse-04')
        intervals = {b['pts']-a['pts'] for a,b in zip(clock, clock[1:])}
        self.assertEqual(intervals, {36, 57})

    def test_actual_occlusion_pixels(self):
        _, _, rgb, spec = self.open('occlude-00')
        j = min(range(len(rgb)), key=lambda j: spec['frames'][j]['visible_target_fraction'])
        self.assertLess(spec['frames'][j]['visible_target_fraction'], .2)
        self.assertEqual(rgb[j, 100, 202].tolist(), [27, 180, 224])
        self.assertEqual(rgb[2, 100, 202].tolist(), [202, 82, 27])

    def test_no_motion_point_abstention(self):
        flat = np.full((180, 320), 120, np.uint8)
        self.assertEqual(fit_point_support(flat, flat), ('insufficient_texture', []))


if __name__ == '__main__':
    unittest.main()
