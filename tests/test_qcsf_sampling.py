import unittest
from fractions import Fraction
from evidenweft_runtime.qcsf.sampling import equal, extend, gaps, plan


class Sampling(unittest.TestCase):
    def test_exact_vfr_boundary_and_nonzero_origin(self):
        a=((0,-5),(1,1),(2,2),(3,13),(4,14),(5,25),(6,26),(7,50))
        self.assertEqual(equal(a,(1,26),4),((1,1),(3,13),(4,14),(5,25)))
        self.assertEqual(gaps(((1,1),(3,13)),(1,26),(1,90000)),
                         (Fraction(0),Fraction(12,90000),Fraction(13,90000)))

    def test_nested_and_strict_different(self):
        a=tuple((i,i) for i in range(256))
        strict=plan("equal",a,(0,256),(16,17,32))
        nest=plan("nested",a,(0,256),(16,17,32))
        self.assertEqual(len(set(strict[0]) & set(strict[1])),2)
        self.assertEqual([len(x) for x in nest],[16,17,32])
        self.assertEqual(nest[2],strict[2])
        self.assertTrue(set(nest[0]) < set(nest[1]) < set(nest[2]))

    def test_reject_incompatible_nested_end_grid(self):
        a=tuple((i,i) for i in range(256))
        with self.assertRaises(ValueError): plan("nested",a,(0,256),(16,17))

    def test_focus_does_not_remove_prior_support(self):
        a=tuple((i,2*i) for i in range(20))
        first=equal(a,(0,40),4)
        chosen=extend(a,(0,40),first,6,focus=((23,28),))
        self.assertTrue(set(first) < set(chosen))
        self.assertTrue(all(23<=p<28 for _,p in set(chosen)-set(first)))

    def test_invalid_and_empty_ranges(self):
        a=((0,0),(1,1))
        self.assertEqual(equal(a,(2,4),3),())
        with self.assertRaises(ValueError): equal(((0,0),(1,0)),(0,5),1)
        with self.assertRaises(ValueError): extend(a,(0,5),((7,7),),2)
        with self.assertRaises(ValueError): plan("equal",a,(0,5),(1,1))
        with self.assertRaises(ValueError): gaps(a,(0,5),(1,0))
