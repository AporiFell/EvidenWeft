"""Validate archived research results against clocks, source support, and rubric semantics."""
import argparse
from hashlib import sha256
from pathlib import Path

from PIL import Image

from common import HERE, STUDY, cohort, digest, read
from analysis import point_cases
from evaluate import panel
from policy import ARMS, calibration_support, cell
from replay import score


def check(root):
    rows = []
    index = read(root / 'witnesses/index.json')
    for case in STUDY['cases']:
        row = read(root / 'cases' / f'{case}.json.gz')
        rows.append(row)
        rubric = read(root / 'rubrics' / f'{case}.json.gz')
        assert row['cohort'] == cohort(case)
        assert row['source_sha256'] == rubric['sha256'] == row['metadata']['source_sha256']
        clock = row['clock']
        native = {int(p): v for p,v in row['measured_properties'].items()}
        assert clock == sorted(native) and len(clock) == len(set(clock))
        result = row['plan']
        d2 = point_cases(row['measured_properties'])['D2']
        partitions = list(result['calibration'].values())
        assert sorted(p for fold in partitions for p in fold['test_clock_pts']) == clock
        for fold in partitions:
            pts, roots = calibration_support(native, fold['test_clock_pts'])
            for record in fold['carrier_cells'].values():
                assert set(record['test_pts']) <= set(fold['test_clock_pts'])
                assert record['observed'] == cell(record['test_pts'], d2)
                for mode in ('video', 'local'):
                    training = record[mode + '_pts']
                    assert record[mode] == cell(training, d2)
                    assert set(training) <= set(fold['eligible_calibration_pts'])
                    a, b = calibration_support(native, training)
                    assert not (a & pts or b & roots)
        assert set(result['arms']) == set(ARMS)
        initial = set(score(result['known'], rubric)['roles'])
        delivery = row['actual_host_delivery']
        observed = set()
        for arm in ARMS:
            entry = result['arms'][arm]
            request = entry['requested']
            observed.update(request)
            assert request[:1] == result['known']
            assert len(request) == len(set(request)) == STUDY['images_per_arm']
            assert set(request) <= set(clock)
            actual = score(request, rubric)
            assert all(entry['matched'][k] == v for k, v in actual.items())
            assert entry['matched']['new_roles'] == sorted(set(actual['roles']) - initial)
            assert set(request) <= set(map(int, row['explicitly_read']))
            if delivery:
                assert request == delivery['requested_per_arm'][arm]
        assert len(observed) == row['matched_originals_deduplicated']
        if delivery:
            assert delivery['source_sha256'] == row['source_sha256']
            assert delivery['metadata_attachments'] == 0
            assert all(c['attachments'] == 0 for c in delivery['calls'] if c['tool'] != 'delivery_request')
            assert observed <= set(map(int, delivery['images']))
        if 'orders' in row:
            a,b = row['orders'].values()
            assert a['output']['A_overlap'] == b['output']['A_overlap']
            assert a['output']['B_native'] == b['output']['B_native']
            for entry in (a,b):
                assert set(entry['output']['C_sparse']) <= set(entry['first_pass'])
                assert entry['new_sparse_measurement'] == sorted(
                    set(entry['output']['C_sparse']) - set(entry['output']['B_native']))
                assert all(set(pts) <= set(clock) for pts in entry['output'].values())
                if entry['range']:
                    assert set(entry['range']['passed']) <= set(entry['range']['tested'])
        for selected in (r for r in index if r['case'] == case):
            p = selected['pts']
            path = root / selected['witness']['file']
            assert digest(path) == selected['native_png_sha256']
            with Image.open(path) as img:
                assert sha256(img.convert('RGB').tobytes()).hexdigest() == selected['pixel_sha256']
            assert native[p]['rgb_sha256'] == selected['pixel_sha256'] == row['explicitly_read'][str(p)]['pixel_sha256']
    assert len({r['source_sha256'] for r in rows}) == len(rows)
    a, b = (next(r for r in rows if r['case'] == f'cr07-h-{x}') for x in ('single-transfer','staggered-transfer'))
    assert a['clock'] == b['clock']
    hashes = lambda r: [r['measured_properties'][str(p)]['rgb_sha256'] for p in r['clock']]
    before, after = hashes(a), hashes(b)
    assert before[0] == after[0] and before[-1] == after[-1] and before != after
    summary = read(root / 'summary.json')
    # JSON projection normalizes any integer dict keys.
    assert panel([r for r in rows if r['cohort'] == 'exposed']) == summary['exposed']
    assert panel([r for r in rows if r['cohort'] == 'holdout']) == summary['holdout']
    assert len(index) == summary['witnesses']
    form = read(root / 'disclosure.json')
    assert len(form['tasks']) == 12 and form['models_run'] == 0
    for item in form['tasks']:
        assert item['full']['options'] == item['expanded_options']
        assert item['compatible'] == [v['id'] for v in item['initial']['compatible']]
        if item['compatible']:
            assert item['wrong_source_rejected']
    print(f'CR-07 verified {len(rows)} clocks, {len(rows) * len(ARMS)} matched selections, {len(index)} native PNGs and 12 forms.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, nargs='?', default=HERE / 'results')
    check(parser.parse_args().root)
