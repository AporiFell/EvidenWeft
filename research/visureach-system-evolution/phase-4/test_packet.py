"""The separate documented packet server can narrow a prepared set, not search the entire video."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image


class PacketTest(unittest.TestCase):
    def test_late_scope_is_not_complete_video(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = dict(start=5, end=8, probe=dict(width=48, height=48))
            entries, features = [], {}
            for i, t in enumerate((5, 6, 7)):
                path = root / f"{i}.png"
                Image.new("RGB", (48, 48), "green" if i == 0 else "red").save(path)
                entries.append(dict(candidate_id=str(i), seconds=t, source_frame=i, pts=t*1000,
                                    time_base="1/1000", in_catalog=True, dimensions=["D6"],
                                    image=dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())))
                features[str(i)] = {"I": 1, "R": 0}
            # A prepared synthetic packet only. No source-file verification by this endpoint.
            source["sha256"] = sha256(b"".join(bytes.fromhex(e["image"]["sha256"]) for e in entries)).hexdigest()
            for row in entries:
                row["source_sha256"] = source["sha256"]
            packet = dict(goal=dict(scope_hint="late"), proposal=dict(source=source, batch=entries),
                          features=features, navigation=dict(wave=dict(unknown_intervals=[]), cues=[]))
            path = root/"prepared.json"
            path.write_text(json.dumps(packet))
            requests = [
                dict(method="tools/list"),
                dict(method="tools/call", params=dict(name="catalog_search", arguments=dict(start=5, end=8))),
                dict(method="tools/call", params=dict(name="delivery_request", arguments=dict(
                    pts=[7000], reason="Inspect the accessible late marker only"))),
            ]
            lines = "".join(json.dumps(dict(jsonrpc="2.0", id=i, **req))+"\n" for i, req in enumerate(requests))
            run = subprocess.run([sys.executable, "-B", "-m", "p224_research.mcp_server",
                                  "--packet", path, "--log", root/"log.jsonl", "--wave"],
                                 input=lines, capture_output=True, text=True, check=True, timeout=30,
                                 cwd=Path(__file__).resolve().parents[3])
            tools, catalog, read = [json.loads(line)["result"] for line in run.stdout.splitlines()]
            self.assertEqual({t["name"] for t in tools["tools"]},
                             {"catalog_search", "wave_query", "delivery_request"})
            text, = catalog["content"]
            result = json.loads(text["text"])
            self.assertEqual(result["source_public_range"], [7, 8])
            self.assertEqual([r["pts"] for r in result["frames"]], [7000])
            self.assertTrue(result["metadata_not_images"])
            _, image = read["content"]
            self.assertEqual(base64.b64decode(image["data"]), (root/"2.png").read_bytes())
