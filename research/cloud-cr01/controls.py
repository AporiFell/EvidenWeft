"""Matched changes to one factor; fixture parameters and scene seed otherwise fixed."""
import argparse
from pathlib import Path

from fixture import cases, generate, save

BASES = ('pulse-00', 'approach-00', 'together-00', 'quiet-00', 'boundary-00')
VARIANTS = (('static_tail', {}), ('motion_tail', {}), ('phase', {}), ('brightness', {}),
            ('contrast', {}), ('clean', {'fps': 25}), ('clean', {'vfr': True}))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    by_name = {s['name']: s for s in cases()}
    names, pairs = [], []
    for base in BASES:
        spec = by_name[base]
        alternate = VARIANTS if base != 'boundary-00' else VARIANTS[:1]
        for condition, overrides in alternate:
            label = next(iter(overrides), condition)
            name = f'{base}--{label}'
            change = spec | {'name': name, 'condition': condition} | overrides
            generate(root, change)
            names.append(name)
            pairs.append({'base': base, 'variant': name, 'change': label,
                          'prefix_pixels_expected_identical': label in ('static_tail', 'motion_tail', 'fps', 'vfr')})
    save(root / 'controls.json', names)
    save(root / 'control-pairs.json', pairs)
    print(len(pairs), 'matched pairs', flush=True)


if __name__ == '__main__':
    main()
