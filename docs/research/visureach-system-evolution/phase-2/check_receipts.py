"""Offline RFC checker, independent of VisuReach. Reads synthetic --detail JSON lines."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys

from jsonschema import Draft202012Validator

SCHEMA = json.loads(Path(__file__).with_name("evidence.schema.json").read_text(encoding="utf8"))
Draft202012Validator.check_schema(SCHEMA)
VALIDATOR = Draft202012Validator(SCHEMA)


def require(ok, code):
    if not ok:
        raise ValueError(code)


def interval(span):
    lo, hi, guard = (F(span[k]) for k in ("start", "end", "guard"))
    require(hi > lo and guard >= 0, "interval")
    return lo, hi


def check(receipt):
    require(VALIDATOR.is_valid(receipt), "schema")
    source = receipt["source"]
    require(receipt["media_id"] == "ew-" + source, "media")
    interval(receipt["request"])
    seen = {}
    visual_roots = set()
    for row in receipt["observations"]:
        key = row["id"]
        data = {k: v for k, v in row.items() if k != "id"}
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        require(sha256(encoded).hexdigest() == key and key not in seen, "identity")
        a, raw = row["anchor"], row["raw"]
        root = f"{source}:{a['stream']}:{a['pts']}:{a['time_base']}"
        base = F(a["time_base"])
        start = a["pts"] * base
        bounds = (start, start + a["duration"] * base)
        if row["channel"] == "asr":
            root += ":pcm"
            simulated = receipt["speech_control"] == "simulated"
            require((row["method"] == "simulated") == simulated, "ASR mode")
            if simulated:
                begin, stop = raw["start"], raw["stop"]
                require(row["quality"] == "simulated", "simulation")
            else:
                require(row["method"].startswith("pocketsphinx-") and raw["model_sha256"], "ASR model")
                begin = raw["words"][0]["start"]
                stop = raw["words"][-1]["end_inclusive"] + 1
            tick = F(raw["tick"])
            require(tick > 0 and 0 <= begin < stop and stop*tick <= F(raw["samples"], raw["rate"]),
                    "ASR extent")
            bounds = start + begin*tick, start + stop*tick
        if row["channel"] == "subtitle":
            require(bounds == (F(str(raw["mcp_start"])), F(str(raw["mcp_end"]))), "caption")
        if row["channel"] == "visual":
            visual_roots.add(root)
        if row["channel"] == "ocr":
            frame = seen.get(row["parent"])
            require(frame and frame["channel"] == "visual" and frame["root"] == root
                    and frame["anchor"] == a and frame["span"] == row["span"]
                    and frame["payload"]["png_sha256"] == raw["png_sha256"], "OCR derivation")
        require(row["asset"] == source and row["root"] == root, "source")
        require(interval(row["span"]) == bounds, "clock")
        seen[key] = row
    finding = receipt["finding"]
    require(finding["visual_roots"] == len(visual_roots), "visual count")
    for key in finding["cues"]:
        require(key in seen and seen[key]["channel"] in {"asr", "subtitle"}, "cue")
    relations = set()
    for edge in finding["links"]:
        require(edge["cue"] in finding["cues"] and edge["other"] in seen, "unknown link")
        left, right = seen[edge["cue"]], seen[edge["other"]]
        require(right["channel"] == edge["other_channel"] and left["root"] != right["root"], "link")
        lo1, hi1 = interval(left["span"])
        lo2, hi2 = interval(right["span"])
        gap = max(lo1, lo2) - min(hi1, hi2)
        require(gap < F(left["span"]["guard"]) + F(right["span"]["guard"])
                and edge["alignment"] == ("nominal" if gap < 0 else "possible"), "alignment")
        if edge["other_channel"] == "visual":
            relations.add(edge["relation"])
    expected = ("conflict" if "conflict" in relations else
                "consistent" if "consistent" in relations else "unresolved")
    require(finding["status_indicator"] == expected, "visual support")


if __name__ == "__main__":
    count = 0
    for count, line in enumerate(sys.stdin, 1):
        check(json.loads(line))
    require(count > 0, "no receipts")
    print(f"{count} local synthetic receipts validated")
