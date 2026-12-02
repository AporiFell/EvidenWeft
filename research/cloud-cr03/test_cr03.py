import unittest
import numpy as np

from media import render,specs
from audit import equivalent
from domains import joined_domains
from evolution import shared_paths,track_bank
from structure import describe_groups


class Tests(unittest.TestCase):
    def test_counterfactual_pixels(self):
        items=list(specs('development'))
        for x,y in zip(items[::2],items[1::2]):
            a,*_=render(x)
            b,*_=render(y)
            np.testing.assert_array_equal(a[0],b[0])
            np.testing.assert_array_equal(a[-1],b[-1])
            self.assertFalse(np.array_equal(a[len(a)//2],b[len(b)//2]))

    def test_opaque_middle_frame_breaks_apparent_endpoint_recovery(self):
        raster=np.random.default_rng(300).integers(0,255,(90,110),dtype=np.uint8)
        middle=raster.copy()
        middle[17:73,19:92]=120
        tracks,alive=track_bank([raster,middle,raster],0,2,[[43,43],[57,48],[65,38]])
        self.assertEqual(tracks.shape,(3,3,2))
        self.assertFalse(any(alive))

    def test_point_links_require_common_native_pts(self):
        a={'pts':[0,1],'indices':[0,1],'paths':[[[[1,1],[2,2]],[[6,1],[7,2]]],
                     [[[31,1],[32,2]],[[36,1],[37,2]]]]}
        b={'pts':[1,2],'indices':[1,2],'paths':[[[[2,2],[3,3]],[[7,2],[8,3]]],
                     [[[32,2],[33,3]],[[37,2],[38,3]]]]}
        self.assertTrue(shared_paths(a,b))
        self.assertFalse(shared_paths(a,b|{'pts':[2,3]}))
        self.assertFalse(shared_paths(a,b|{'paths':[[],b['paths'][1]]}))

    def test_cross_tile_expansion_abstains_for_mixed_motion(self):
        a=np.asarray([[18,10],[21,10],[18,16],[21,16],[25,10],[30,10],[25,16],[30,16]],dtype=np.float32)
        zeros=np.zeros(len(a))
        b=a+[3,0]
        groups=describe_groups(a,b,zeros,zeros,'coherent')
        self.assertEqual(len(groups),2)
        self.assertEqual(len(joined_domains(groups,a,b,zeros,zeros)),1)
        b[4:]+=[5,0]
        groups=describe_groups(a,b,zeros,zeros,'coherent')
        self.assertEqual(len(joined_domains(groups,a,b,zeros,zeros)),2)

    def test_equivalence_accepts_same_reverse_orientation(self):
        a={'state':'approaching','layers':[1,2],'delta_xy':[3,0],
           'positions':[[[13,1],[40,1]],[[16,1],[40,1]]]}
        b=a|{'delta_xy':[-3,0],'positions':[z[::-1] for z in a['positions']]}
        self.assertTrue(equivalent(a,b,5))
        self.assertFalse(equivalent(a,b|{'layers':[0,2]},5))


if __name__=='__main__':
    unittest.main()
