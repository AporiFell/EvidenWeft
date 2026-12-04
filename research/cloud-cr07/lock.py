"""Verify the pre-generation strategy, evaluator, and fixture recipes."""
import argparse
from common import HERE, STUDY, digest, dump, read

FILES = ('study.json', 'common.py', 'policy.py', 'prepare.py', 'fixtures.py', 'navigation.mjs',
         'orders.py', 'evaluate.py', 'test_protocol.py', 'lock.py')


def seal():
    return {'pins': STUDY['pins'], 'sha256': {name: digest(HERE / name) for name in FILES},
            'holdout': [k for k, v in STUDY['cases'].items() if v[0] == 'new']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    target = HERE / 'evaluation-lock.json'
    if args.freeze:
        dump(target, seal())
    else:
        assert read(target) == seal(), 'CR-07 frozen evaluation inputs changed'
