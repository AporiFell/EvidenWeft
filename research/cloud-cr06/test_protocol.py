"""Tests for epistemic accounting, immutable scope joins and policy invariants."""
import unittest
from itertools import product

from analysis import count, compose, matrices, spread, confirmed, wall_scope
from requirement import direct_filter


class TestContract(unittest.TestCase):
    def test_deduplicated_denominator_and_unknown(self):
        ranks=count([7,9,9,11],{7:True,9:False,11:None})
        self.assertEqual((ranks['n'],ranks['pass'],ranks['fail'],ranks['unknown']),(3,1,1,1))
        self.assertEqual(ranks['weight'],1/3)
        self.assertEqual(ranks['interval'],[1/3,2/3])
        self.assertIsNone(count([], {})['weight'])
        self.assertIsNone(confirmed([count([], {})]))

    def test_unknown_compound(self):
        for left,right in product((True,False,None),repeat=2):
            self.assertIs(compose(left,right,'and'),compose(right,left,'and'))
            self.assertIs(compose(left,right,'or'),compose(right,left,'or'))
        self.assertIs(compose(False,None,'and'),False)
        self.assertIs(compose(True,None,'or'),True)
        self.assertIsNone(compose(True,None,'and'))
        self.assertIsNone(compose(False,None,'or'))

    def test_constraint_and_exclusion(self):
        flags={'a':{'D1'},'b':{'D2'},'c':{'D1','D2'},'d':set()}
        self.assertEqual(direct_filter(flags,[(('D1',),'any','not_needed')],[]),list(flags))
        self.assertEqual(direct_filter(flags,[(('D1',),'any','unknown')],['D2']),['a','d'])
        self.assertEqual(direct_filter(flags,[(('D1','D2'),'all','yes')],[]),['c'])
        self.assertEqual(direct_filter(flags,[(('D1','D2'),'any','no')],[]),['d'])
        self.assertEqual(direct_filter(flags,[(('D1',),'any','yes')],['D1']),[])

    def test_monotonic_clock_and_embargo(self):
        pts=[i*100+7*(i%3) for i in range(80)]
        native={str(p):{'clock':[i,p/1000]} for i,p in enumerate(pts)}
        phase,eligible=wall_scope({},native)
        self.assertEqual(set(phase.values()),set(range(4)))
        self.assertEqual(len(eligible),56)
        self.assertEqual(set(spread(pts)),set(pts))
        self.assertEqual(len(spread(pts)),len(pts))


if __name__=='__main__':
    unittest.main()
