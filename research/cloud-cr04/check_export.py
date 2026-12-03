"""Validate research artifact joins, optional regressions and the exported originals."""
import argparse
import csv
from hashlib import sha256
from math import comb
from pathlib import Path

from PIL import Image

from export import FULL, digest, read, summarize

HERE = Path(__file__).resolve().parent


def verify(path):
    rows = read(path / 'cases.json.gz')
    assert len(rows) == len({r['sha256'] for r in rows}) == 25
    assert {split: summarize([r for r in rows if r['split'] == split]) for split in ('development', 'holdout')} == read(path / 'summary.json')
    rubrics = read(path / 'rubrics.json.gz')
    locators = read(path / 'locators.json')
    for r in rows:
        case = r['case']
        rubric = rubrics[case]
        refs = locators[case]
        assert r['sha256'] == rubric['sha256']
        assert r['role_windows'] == rubric['roles']
        assert r['native_clock'] == sorted({f['pts'] for f in rubric['frames']})
        support = read(path / refs['support'])
        assert len(support) == r['nomination']['combos'][FULL]['addresses']
        for sample in support:
            assert sample['pts'] in r['native_clock'] and sample['frame_id'].startswith(r['sha256'])
            assert sample['roles'] == [k for k,v in rubric['roles'].items() if sample['pts'] in v]
        receipts = read(path / refs['receipt'])['receipts']
        query = receipts['query']
        assert query['source_sha256'] == r['sha256']
        base = query['modes']['A']
        for mode in ('A', 'B', 'C', 'D'):
            value = query['modes'][mode]
            assert value['opened'] == r['sha256'] and value['metadata_attachments'] == 0
            assert value['routes']['time'] == base['routes']['time']
            assert all(value['receipts'][k] == v for k,v in base['receipts'].items())
        receipts_for_route = read(path / refs['evolution'])
        assert len(receipts_for_route) == r['evolution']['rows']
        if 'amr_query' in receipts:
            amr = receipts['amr_query']
            assert amr['metadata_attachments'] == 0
            for method in ('Time','Space'):
                cold, warm = amr[method.lower()], amr['repeat' + method]
                assert warm['cache_hit'] and cold['scoped_calculations'] == warm['scoped_calculations']
    for entry in read(path / 'witnesses/index.json'):
        original = path / entry['image']
        assert digest(original) == entry['png_sha256']
        with Image.open(original) as im:
            assert im.size == (320, 180) and sha256(im.tobytes()).hexdigest() == entry['pixel_sha256']
        assert rubrics[entry['case']]['sha256'] == entry['source_sha256']
    public = path / 'agent-protocol-public.json'
    sealed = read(path / 'agent-protocol-sealed.json')
    assert digest(public) == sealed['sha256_public']
    assert set(read(public)['tasks']) == set(sealed['rubrics'])
    with (path / 'ablation.csv').open(encoding='utf8') as csvfile:
        assert sum(1 for _ in csv.DictReader(csvfile)) == len(rows) * (
            sum(comb(6, n) for n in (1, 2, 3, 5, 6)) + 6)
    model = read(path / 'regression.json')
    assert len(model['release_output_switches']['release_channel_toggles']) == 6
    assert model['capability_registration']['passed'] and read(public)['models_run'] == 0
    print(f'Validated {len(rows)} sources, frozen rubrics, matrices, receipts, native pixels and regressions.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', nargs='?', type=Path, default=HERE / 'results')
    verify(parser.parse_args().path.resolve())
