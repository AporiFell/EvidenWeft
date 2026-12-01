"""Shift the actual analysis boundary with input PTS and D1-D6 unchanged."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import cv2

from evaluate import read
from fixture import probe, save


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    cv2.setNumThreads(1)
    runtime = root/'runtime/plugin'
    sys.path[:0] = [str(runtime/'python'), str(runtime/'vendor/P2_24'), str(root/'history/benchmark')]
    from stage14_scan import arm_run
    import resumable

    case = 'boundary-02'
    video = root/'media'/case/'source.mp4'
    stream, rows = probe(video)
    dest = root/'window-shift-31'
    scan = resumable.scan

    def shifted(video, dest, fps, limit, width, window_seconds, disabled):
        assert window_seconds == 30
        return scan(video, dest, fps, limit, width, 31, disabled)

    if not dest.exists():
        with patch.object(resumable, 'scan', shifted):
            arm_run(runtime, video, rows, stream, 'C', dest)
    original = root/'predictions'/case/'C'
    outcomes = {}
    for width, folder in [(30,original),(31,dest)]:
        receipt = read(folder/'receipt.json')
        assert receipt['source_frame_count'] == len(rows)
        frames = read(folder/'catalog.json')['frames']
        outcomes[width] = {
            'pool_sha_agrees': receipt['source_sha256']==read(original/'receipt.json')['source_sha256'],
            'windows': receipt['windows'],
            'pair_rows_near_boundary': [
                {'target_pts':r['pts'],'reference_pts':r['pair_from_pts'],'neighborhood_pts':r['neighborhood_pts']}
                for r in receipt['measurements'] if 29800 <= r['pts'] <= 30200],
            'catalogue_near_boundary': [
                {'pts':f['pts'],'dimensions':f['image_dimensions']} for f in frames if 29800 <= f['pts'] <= 30200]}
    save(root/'window-shift-results.json',outcomes)
    print('C source clock fixed, near-boundary measurements recorded at 30/31 seconds')
