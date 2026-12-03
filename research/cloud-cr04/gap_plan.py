"""Use the frozen DACF path metric to propose a source-bound investigation."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np

from pipeline import DENSITY_CASES, digest, read, write

DACF = 'ff914ebf705dc68552e664ac9cc9b491e56b3c2d62d3a23d4feba77aa65d9c1a'


def plan(root, case, sampling):
    analysis = root / 'predictions' / case
    scan = read(analysis / 'scan.json')
    manifest = read(root / 'bundle' / case / 'manifest.json')
    pool = manifest['pool']
    time = {r['pts']: r['seconds'] for r in pool}
    pts = sorted(time)
    score = {tuple(edge['pts']): edge['raw_mad'] for edge in scan['edges']}
    coords, edges, total = sampling.cumulative(pts, time, lambda a, b: score.get((a, b)), .32)
    catalog = [r['pts'] for r in pool if r['in_catalog']]
    anchors = sorted({catalog[round(i * (len(catalog) - 1) / 7)] for i in range(8)} | {pts[0], pts[-1]})
    # Use public catalogue anchors, compared in the cumulative measured change coordinate.
    selected, candidates = sampling.ranked_gaps(coords, pts, set(anchors), time, pts,
                                                  [('source', pts[0], pts[-1])], (.015, .03, .06), False)
    fallback = selected is None
    if fallback:
        choices = [(p, q) for p, q in zip(anchors, anchors[1:]) if any(p < r < q for r in pts)]
        lo, hi = max(choices, key=lambda p: time[p[1]] - time[p[0]])
    else:
        lo, hi = selected['bounds']
    inside = [edge for edge in scan['edges'] if lo <= edge['pts'][0] < edge['pts'][1] <= hi]
    best = max(inside, key=lambda e: max(e['tile_mad']))
    tile = int(np.argmax(best['tile_mad']))
    width, height = [manifest['probe'][key] for key in ('width', 'height')]
    scan_w, scan_h = scan['analysis_size']
    ys = np.cumsum([0, *map(len, np.array_split(np.arange(scan_h), 4))])
    xs = np.cumsum([0, *map(len, np.array_split(np.arange(scan_w), 6))])
    y, x = divmod(tile, 6)
    # Pad a responding tile by one study tile on each side, bounded by native extent.
    p, q = round(xs[max(0, x - 1)] * width / scan_w), round(ys[max(0, y - 1)] * height / scan_h)
    r, s = round(xs[min(6, x + 2)] * width / scan_w), round(ys[min(4, y + 2)] * height / scan_h)
    roi = [p, q, r - p, s - q]
    clock = [{'pts': r['pts'], 'seconds': r['seconds'], 'frame': r['source_frame']} for r in pool]
    def node(key, parent, a, b, known, children):
        return {'id': key, 'parent_id': parent, 'kind': 'source' if parent is None else 'scoped_comparison',
                'bounds_pts': [a, b], 'start': time[a], 'end': time[b], 'known_pts': known, 'children': children,
                'nominees': [p for p in catalog if a <= p <= b], 'stops': {}}
    output = root / 'gap' / case
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'plan.json', {'sha256': manifest['video_sha256'], 'time_base': manifest['time_base'],
                                 'width': width, 'height': height, 'clock': clock, 'edges': [], 'nodes': [
                                     node('source', None, pts[0], pts[-1], anchors, ['investigation']),
                                     node('investigation', 'source', lo, hi, [lo, hi], [])]})
    write(output / 'dacf.json', {'source_sha256': manifest['video_sha256'], 'time_base': manifest['time_base'],
                                 'implementation_sha256': DACF, 'scan_sha256': digest(analysis / 'scan.json'),
                                 'scan_trigger_ranges': scan['investigation_ranges'],
                                 'total_cumulative_raw_mad': total, 'inapplicable_links': sum(not e['applicable'] for e in edges),
                                 'initial_anchors': anchors, 'candidates': candidates, 'selected': selected,
                                 'fallback_to_time': fallback, 'scope': [lo, hi], 'native_roi': roi,
                                 'roi_peak_adjacent_comparison': best, 'path_edges': edges})
    print(case, 'DACF gap', (lo, hi), 'known position', selected is not None, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('split', choices=('development', 'holdout'))
    args = cli.parse_args()
    root = args.root.resolve()
    source = root / 'dacf-sampling.py'
    assert digest(source) == DACF
    module = importlib.util.spec_from_file_location('dacf_frozen', source)
    sampling = importlib.util.module_from_spec(module)
    module.loader.exec_module(sampling)
    for case in read(root / f'{args.split}.json'):
        if any(case.endswith('-' + name) for name in DENSITY_CASES):
            plan(root, case, sampling)
