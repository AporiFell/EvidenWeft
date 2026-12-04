"""Validate strategy invariants on frozen exposed material before rendering new clips."""
import unittest
from pathlib import Path

from common import CR06, STUDY, read
from policy import ARMS, build_plan, calibration_support, history_baseline
from replay import score


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = read(CR06 / 'results/rows/cr04-d-micro.json.gz')['origins']
        cls.native = {int(p): row for p, row in cls.doc['native'].items()}
        cls.plan = build_plan(cls.doc, {'views': {'time': [], 'common_root': []}}, history_baseline())

    def test_shared_initial_evidence_and_full_time_access(self):
        clock = set(self.doc['clock'])
        self.assertEqual(set(self.plan['arms']), set(ARMS))
        for arm in self.plan['arms'].values():
            self.assertEqual(len(set(arm['requested'])), STUDY['images_per_arm'])
            self.assertEqual(arm['requested'][:1], self.plan['known'])
            self.assertTrue(set(arm['requested']) <= clock)
        union = set()
        for block in self.plan['calibration'].values():
            union.update(block['test_clock_pts'])
        self.assertEqual(union, clock)

    def test_calibration_disjoint_support_and_roots(self):
        for block in self.plan['calibration'].values():
            test_addresses, test_roots = calibration_support(self.native, block['test_clock_pts'])
            for cell in block['carrier_cells'].values():
                for method in ('video', 'local'):
                    addresses, refs = calibration_support(self.native, cell[f'{method}_pts'])
                    self.assertFalse(addresses & test_addresses)
                    self.assertFalse(refs & test_roots)
                    stats = cell[method]
                    self.assertEqual(stats['n'], stats['pass'] + stats['fail'] + stats['unknown'])

    def test_references_require_known_negative(self):
        for row in self.plan['reference_choices']:
            self.assertIs(self.native[row['pts']]['properties']['D2']['value'], False)

    def test_order_uses_distinct_clock_addresses(self):
        rubric = {'roles': {'before': [4, 9], 'after': [4, 12]}, 'combinations': [['before', 'after']]}
        self.assertEqual(score([4, 9], rubric)['ordered'], [])
        self.assertEqual(score([12, 4], rubric)['ordered'], [['before','after']])


if __name__ == '__main__':
    unittest.main()
