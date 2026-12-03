"""Replay CR-04 native delivery in original host order, scoring after replay."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
import re

HERE = Path(__file__).resolve().parent
DIMS = ('A','B','C','D')
BUDGETS = (2,4,6,8,12,16,24)
PATTERN = re.compile(r'\bpts=(-?\d+)\b')


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as f:
        return json.load(f)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.gz':
        with gzip.GzipFile(filename=path, mode='wb', mtime=0) as f:
            f.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode())
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def unique(pts):
    return list(dict.fromkeys(pts))


def score(pts, rubric):
    addresses = set(pts)
    roles = {k: sorted(addresses.intersection(v)) for k,v in rubric['roles'].items()}
    sequences = []
    for group in rubric['combinations']:
        previous = float('-inf')
        for role in group:
            next_pts = next((p for p in roles[role] if p > previous), None)
            if next_pts is None:
                break
            previous = next_pts
        else:
            sequences.append(group)
    slots = set().union(*(set(v) for v in roles.values()))
    return {'n': len(addresses), 'roles': [k for k,v in roles.items() if v], 'role_pts': roles,
            'ordered': sequences, 'outside': len(addresses - slots),
            'additional_addresses_same_role': len(slots) - sum(bool(v) for v in roles.values())}


def trace(mode):
    actual, requested = [], []
    for call in mode['calls']:
        if call['tool'] != 'delivery_request':
            assert call['attachments'] == 0
            continue
        value = call['value']
        pts = list(map(int, PATTERN.findall(value['envelope'])))
        png = [x['attachmentId'] for x in value['images']]
        assert len(pts) == value['delivered'] == call['attachments'] == len(png)
        assert set(pts) == set(call['args']['pts'])
        assert all(mode['receipts'][str(p)] == h for p,h in zip(pts,png,strict=True))
        requested.extend(call['args']['pts'])
        actual.extend(pts)
    assert set(map(int, mode['receipts'])) == set(actual)
    return unique(actual), unique(requested)


def historical():
    root = HERE.parent / 'cloud-cr04' / 'results'
    rubrics = read(root/'rubrics.json.gz')
    rows=[]
    for case,rubric in rubrics.items():
        path = root/'receipts'/f'{case}.json.gz'
        modes = read(path)['receipts']['query']['modes']
        traces = {a: trace(modes[a]) for a in DIMS}
        budgets = [b for b in BUDGETS if all(len(traces[a][0]) >= b for a in DIMS)]
        natural = {a:score(traces[a][0],rubric) for a in DIMS}
        rows.append({'case':case,'historical_split':rubric['spec']['partition'],'sha256':rubric['sha256'],
                     'receipt_sha256':sha256(path.read_bytes()).hexdigest(), 'natural':natural,'delivery':traces,
                     'metadata_counts':{a:sum(c['attachments']==0 for c in modes[a]['calls']) for a in DIMS},
                     'prefix':{b:{a:score(traces[a][0][:b],rubric) for a in DIMS} for b in budgets},
                     'request_prefix':{b:{a:score(traces[a][1][:b],rubric) for a in DIMS} for b in budgets}})
    totals = [sum(len(row['natural'][a]['roles']) for row in rows) for a in DIMS]
    assert totals == [45,52,52,52], totals
    return rows


if __name__ == '__main__':
    import sys
    dump(Path(sys.argv[1]),historical())
