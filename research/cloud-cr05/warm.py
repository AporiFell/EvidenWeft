"""Prepare the lossless native cache shared by matched controls, on exact source clocks."""
import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from replay import read
from hashlib import file_digest


def warm(root, output, case):
    manifest = read(root/'bundle'/case/'manifest.json')
    source = root/'media'/case/'source.mp4'
    with source.open('rb') as f:
        source_hash = file_digest(f,'sha256').hexdigest()
    assert source_hash==manifest['video_sha256']
    target = output/case/'source-native'/source_hash
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        assert len(list(target.glob('frame_*.png')))==manifest['source_frame_count']
        return
    import json
    actual=json.loads(subprocess.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-show_frames',
        '-show_entries','frame=pts', '-of','json',source]))['frames']
    assert [f['pts'] for f in actual]==[r['pts'] for r in manifest['pool']]
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged=Path(tmp)/'native'
        staged.mkdir()
        subprocess.run(['ffmpeg','-v','error','-xerror','-threads','1','-filter_threads','1','-noautorotate','-i',source,
            '-map','0:v:0','-vf','format=rgb24','-fps_mode','passthrough','-threads','1','-start_number','0',
            staged/'frame_%d.png'],check=True)
        assert all((staged/f'frame_{i}.png').is_file() for i in range(len(actual)))
        assert len(list(staged.iterdir()))==len(actual)
        staged.rename(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('case')
    args=parser.parse_args()
    warm(args.root,args.output,args.case)
