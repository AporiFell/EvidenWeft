"""Authenticate generated holdout runs against the locked CR-04 research recipes."""
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
paths = ('evaluation-lock.json', 'pipeline.py', 'navigation.mjs', 'gap_plan.py', 'gap.mjs', 'score.py', 'regression.py')
result = {p: sha256((root / p).read_bytes()).hexdigest() for p in paths}
lock = root / 'toolchain-lock.json'
if sys.argv[1:] == ['--write']:
    lock.write_text(json.dumps(result, indent=2) + '\n')
elif json.loads(lock.read_text()) != result:
    raise SystemExit('Toolchain differs from the frozen holdout recipe')
