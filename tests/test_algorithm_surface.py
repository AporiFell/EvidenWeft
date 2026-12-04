"""Guard the public algorithm surface against future archive-only migrations."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from dacf_research.field import Bank
from dacf_round3.acquire import Reader
from if16_research.nominate import nominate
from if16_research.select import merge
from if17_research.catalog import build_catalog
from p1.core import quality
from p223_research.features import figure2


class AlgorithmSurfaceTest(unittest.TestCase):
    def test_nominate_and_build_catalogue(self):
        gray = np.random.default_rng(4).integers(0, 256, (120, 160), dtype=np.uint8)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        frames = [
            {"rgb": rgb, "gray": gray, "time_base": "1/5", "t": i / 5, "pts": i, "source_frame": i}
            | quality(gray)
            for i in range(4)
        ]
        source = {"sha256": "test-source", "path": "test-source.mp4", "probe": {"width": 160, "height": 120}}
        channels, _, _ = nominate(frames, source)
        self.assertEqual(set(channels), {"D1", "D2", "D3", "D4", "D5", "D6"})
        self.assertTrue(channels["D6"])
        merged = merge(frames, source, channels)
        # Test metadata assembly separately from original image decoding.
        references = {row["frame_id"]: {"pts": row["pts"]} for row in merged}
        with TemporaryDirectory() as out:
            catalogue = build_catalog(merged, source, references, Path(out))
        self.assertEqual([row["pts"] for row in catalogue], [0, 1, 2, 3])

    def test_transition_and_relation_imports(self):
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        bank = Bank({0: {"rgb": rgb}}, {}, None)
        self.assertEqual(bank.metric(0, 0)["gray"], 0)
        self.assertTrue(callable(Reader.read))
        self.assertTrue(callable(figure2))
