"""Pass a full three-case prototype run on stdin. Nothing is written to disk."""
from copy import deepcopy
from hashlib import sha256
import json
import sys

from check_receipts import check, require


def alter(receipt, field, value):
    row = receipt["observations"][-1]
    require(row["channel"] == "ocr", "need original plus OCR")
    row[field] = value
    del row["id"]
    row["id"] = sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rejected(receipt, expected):
    try:
        check(receipt)
    except ValueError as exc:
        require(str(exc) == expected, "unexpected rejection")
        return
    raise AssertionError("accepted mutated receipt")


if __name__ == "__main__":
    original = json.loads(next(sys.stdin))
    check(original)
    for field, value, code in [("scope", "visual_region", "schema"),
                               ("asset", "0"*64, "source"),
                               ("parent", "0"*64, "OCR derivation")]:
        copy = deepcopy(original)
        alter(copy, field, value)
        rejected(copy, code)
    for key, value, code in [("status_indicator", "consistent", "visual support"),
                             ("button_press", "verified", "schema"),
                             ("visual_roots", 2, "visual count")]:
        copy = deepcopy(original)
        copy["finding"][key] = value
        rejected(copy, code)
    copy = deepcopy(original)
    copy["observations"][1]["span"]["start"] = "0"
    rejected(copy, "identity")
    print("7 invalid variants rejected")
