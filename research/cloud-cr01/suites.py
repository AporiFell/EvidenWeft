"""Fixed, stratified execution subsets for a four-core environment."""
import argparse
from pathlib import Path

from fixture import cases, save

if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    by_split = {'core': [], 'frozen': [], 'independent': []}
    for row in cases():
        v = row['variant']
        split = row['partition']
        if split == 'development' and v in (0, 2, 5):
            by_split['core'].append(row['name'])
        if split == 'regression' and v in (9, 10):
            by_split['frozen'].append(row['name'])
        if split == 'holdout' and (v in (12, 14) or row['scene'] in ('split', 'parallax') and v in (0, 3, 8)):
            by_split['independent'].append(row['name'])
    for name, members in by_split.items():
        save(args.root / f'{name}.json', members)
        print(name, len(members))
