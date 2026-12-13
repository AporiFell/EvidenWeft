"""Shadow checks only. Recompute all nominations, then check predicted reuse at each boundary."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from if16_research.common import RULES, frame_key, sequence
from if16_research.nominate import nominate


def source_frames(root):
    path = root / "clock.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=4:duration=20.25",
                    "-c:v", "libx264", "-threads", "1", "-crf", "18", "-pix_fmt", "yuv420p", path],
                   check=True)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=pts,pts_time:stream=time_base", "-of", "json", path]))
    pixels = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-noautorotate", "-i", path, "-map", "0:v:0",
        "-vf", "scale=320:180,format=rgb24", "-fps_mode", "passthrough", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "pipe:1"])
    size = 320*180*3
    if len(pixels) != len(probe["frames"])*size:
        raise ValueError("frame count mismatch")
    rows = []
    for i, frame in enumerate(probe["frames"]):
        png = root / f"{i}.png"
        Image.frombytes("RGB", (320, 180), pixels[i*size:(i+1)*size]).save(png)
        rows.append(dict(source_frame=i, t=float(frame["pts_time"]), pts=frame["pts"],
                         time_base=probe["streams"][0]["time_base"], image=str(png)))
    return {"sha256": sha256(path.read_bytes()).hexdigest()}, sequence(rows)


def rebind(row, center, positions):
    """Only local positions change. Frame IDs, ordering, matrices and all fields survive."""
    return row | dict(i=center, comparisons=[
        r | {"sample": positions[r["frame_id"]]} for r in row["comparisons"]])


class Neighborhood(unittest.TestCase):
    def test_ordered_support(self):
        with TemporaryDirectory() as temp:
            source, frames = source_frames(Path(temp))
            self.assertEqual([r["t"] for r in frames], [i/4 for i in range(81)])
            radius = RULES["local"]["neighbor_offset"]
            self.assertEqual(radius, 4)
            # One immutable source, conversion, implementation and protocol in this process.
            seen, centers, registrations, adjacent = {}, {}, {}, {}
            hits = dict(support=0, changed_support=0, wrong_center=0, wrong_candidates=0,
                        motion=0, registration=0, successful_registration=0)
            for lo in (0, 5, 10):
                window = [f for f in frames if lo <= f["t"] <= lo+10]
                names = [frame_key(source, row) for row in window]
                positions = {name: i for i, name in enumerate(names)}
                _, foreground, motion = nominate(window, source)
                for i, row in enumerate(foreground):
                    center = names[i]
                    context = names[max(0, i-radius):i+radius+1]
                    support = (center, tuple(context))
                    if support in seen:
                        self.assertEqual(rebind(seen[support], i, positions), row)
                        hits["support"] += 1
                    elif center in centers:
                        hits["changed_support"] += 1
                        # Compare globalized results so a changed local index alone cannot fail.
                        all_positions = {frame_key(source, f): f["source_frame"] for f in frames}
                        previous = centers[center]
                        hits["wrong_center"] += int(rebind(previous, 0, all_positions)
                                                    != rebind(row, 0, all_positions))
                        hits["wrong_candidates"] += int(previous["candidates"] != row["candidates"])
                    seen[support], centers[center] = row, row
                    if window[i]["sharpness"] < 8:
                        self.assertEqual(row["state"], "quality_abstention")
                        continue
                    matrices = {q["frame_id"]: q["matrix"] for q in row["comparisons"]}
                    for neighbor in context:
                        if neighbor == center:
                            continue
                        key = neighbor, center
                        matrix = matrices.get(neighbor)
                        if key in registrations:
                            self.assertEqual(registrations[key], matrix)
                            hits["registration"] += 1
                            hits["successful_registration"] += int(matrix is not None)
                        registrations[key] = matrix
                for i, result in motion.items():
                    pair = names[i-1], names[i]
                    if pair in adjacent:
                        self.assertEqual(adjacent[pair], result)
                        hits["motion"] += 1
                    adjacent[pair] = result
            self.assertEqual((hits["support"], hits["changed_support"], hits["motion"]), (26, 16, 40))
            self.assertGreater(hits["wrong_center"], 0)
            self.assertGreater(hits["successful_registration"], 0)
            print(json.dumps(dict(source=source["sha256"], frames=len(centers), directed=len(registrations),
                                  unique_supports=len(seen), unique_motion=len(adjacent), repeats=hits)))


if __name__ == "__main__":
    unittest.main()
