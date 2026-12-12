"""Source binding, sharing, guarded fallback, and packet-order independent addresses."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from evidenweft_runtime import decode_planning as dp
from evidenweft_runtime import demand


class DecodePlanTests(TestCase):
    def setUp(self):
        self.clock = [dict(frame=i, pts=p) for i, p in enumerate([3, 5, 80, 145, 190])]
        self.source = dict(sha256="abc", time_base="1/1000")
        self.index = dict(schema="sequential-rgb-v1", format="rgb24", source="abc",
                          time_base="1/1000", pts=[3, 5, 80, 145, 190], size=[2, 2],
                          decoder="build", version="ffmpeg version foo", keys=[0, 2], rgb=["x"]*5)

    def test_binding_and_damage(self):
        with TemporaryDirectory() as folder, patch.object(dp, "digest", return_value="build"):
            file = Path(folder)/"index"

            def put(doc):
                body = json.dumps(doc).encode()
                file.write_bytes(sha256(body).digest()+body)

            def load():
                return dp.load_index(self.source, self.clock, (2, 2), file)
            put(self.index)
            self.assertEqual(load(), self.index)
            file.write_bytes(file.read_bytes()[:-1])
            self.assertRaises(ValueError, load)
            for change in [dict(time_base="1/90"), dict(size=[2, 3]), dict(keys=[2, 0]),
                           dict(source="other"), dict(decoder="other"), dict(pts=[0, 5, 80, 145, 190])]:
                put(self.index | change)
                self.assertRaises(ValueError, load)
            for pts in [[3, 5, 5, 145, 190], [3, 70, 4, 145, 190]]:
                put(self.index | dict(pts=pts))
                self.clock = [dict(frame=i, pts=p) for i, p in enumerate(pts)]
                self.assertRaises(ValueError, load)

    def test_nonuniform_clock(self):
        self.assertEqual(dp.predecessor(self.index, 1), 0)
        self.assertEqual(dp.predecessor(self.index, 4), 2)
        self.assertEqual(dp.expression(self.index["pts"], [1, 2, 4]),
                         r"between(pts\,5\,80)+between(pts\,190\,190)")

    def test_shared_reads_are_not_shared_completion(self):
        def consume(data, audit, trace):
            return list(data), audit["decoder_output"]

        def decode(video, size, count, *, pix_fmt, ordinals):
            self.assertEqual(ordinals, [1, 2, 4])
            yield from [np.full((2, 2, 3), i, np.uint8) for i in ordinals]

        jobs = {7: ([1, 2], consume), 9: ([2, 4], consume)}
        with TemporaryDirectory() as folder, patch.object(dp, "raster_stream", side_effect=decode) as read:
            result = dp.dispatch("unused", self.source, self.clock, (2, 2), Path(folder), {}, jobs)
            self.assertEqual(result.finish(7, *jobs[7]), ([1, 2], [1, 2]))
            self.assertEqual(result.finish(9, *jobs[9]), ([2, 4], [2, 4]))
            self.assertEqual(read.call_count, 1)
            self.assertFalse((Path(folder)/"nominations").exists())
            self.assertFalse((Path(folder)/"partial-v1").exists())
            again = dp.dispatch("unused", self.source, self.clock, (2, 2), Path(folder), {}, jobs)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(again.finish(7, *jobs[7]), ([1, 2], []))

    def test_reject_one_corrupt_slice(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            demand._save_pak_batch(path, {i: np.full((2, 2, 3), i, np.uint8) for i in (3, 4)}, 12)
            file, = path.glob("*.pak")
            file.write_bytes(b"Z"+file.read_bytes()[1:])
            wanted = {3, 4}
            good = demand._load_pak_ordinals(path, wanted, 2, 2, 12, checked=True)
            self.assertEqual(list(good), [4])
            self.assertEqual(wanted, {3})

    def test_unsafe_or_incomplete_seek_cannot_publish(self):
        plan = dp.Physical(self.source, self.clock, (2, 2), {})
        plan.trace["mode"] = "D"
        with patch.object(dp, "load_index", return_value=self.index), \
                patch.object(dp, "seek", side_effect=ValueError("short_output")), \
                patch.object(dp, "raster_stream", return_value=[3, 4]) as original:
            values = list(plan.decode("unused", (2, 2), 2, pix_fmt="rgb24", ordinals=[3, 4]))
            self.assertEqual(values, [3, 4])
            original.assert_called_once()
            self.assertEqual(plan.trace["segments"][0]["rejected"], "short_output")

    def test_dynamic_groups(self):
        index = {"keys": list(range(0, 1200, 24)), "pts": [80*i+(i%7) for i in range(1200)]}
        self.assertEqual(dp.adaptive(index, [5, 6, 20])[0], [(0, [5, 6, 20])])
        self.assertEqual(dp.adaptive(index, [306, 402])[0], [(288, [306, 402])])
        self.assertEqual(dp.adaptive(index, [306, 902])[0], [(288, [306]), (888, [902])])
        dense = list(range(300))
        self.assertEqual(dp.adaptive(index, dense)[0], [(0, dense)])
        self.assertEqual(dp.adaptive(index, [])[0], [])
