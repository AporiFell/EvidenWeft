from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from fixtures import legacy, render, specs, owner_masks, sprite_sizes
from measure import geometry, centered_arm
from runner import comparison_plan, read
from structure import describe_groups, reference_model, transform


class Relationships(unittest.TestCase):
    def test_center_is_an_exact_coordinate_reexpression(self):
        before=[[23.125,41.25],[61.75,26.125]]
        after=[[24.5,40.25],[60.25,29.75]]
        g=geometry(before,after,(0,0))
        center,r2,error=centered_arm([{'id':0,'before':before[0],'after':after[0]},
                                      {'id':1,'before':before[1],'after':after[1]}],
                                     [{'groups':[0,1],'geometry':g,'relation':'approaching'}],320,180)
        self.assertEqual(error,0)
        self.assertEqual(r2[0]['geometry']['relative_vector_before_xy'],g['relative_vector_before_xy'])
        self.assertEqual(r2[0]['geometry']['distance_delta_px'],g['distance_delta_px'])
        self.assertEqual(r2[0]['geometry']['angle_delta_deg'],g['angle_delta_deg'])
        self.assertEqual(r2[0]['geometry']['displacements_xy'],g['displacements_xy'])
        self.assertEqual(center,[159.5,89.5])
        self.assertNotEqual(r2[0]['geometry']['positions'],g['positions'])

    def test_coherence_splits_disjoint_movements_within_tile(self):
        a=np.array([[4.,4.],[8.,4.],[4.,9.],[8.,9.],[12.,12.],[17.,12.],[12.,17.],[17.,17.]])
        b=a+np.array([[3.,0.]]*4+[[-3.,0.]]*4)
        k=np.zeros(8)
        result=describe_groups(a,b,k,k,'coherent')
        self.assertEqual(len(result),2)
        self.assertEqual({tuple(r['delta']) for r in result},{(3.,0.),(-3.,0.)})

    def test_holdout_fit_selects_valid_global_similarity(self):
        a=np.array([[x,y] for y in range(16,161,12) for x in range(14,306,13)],np.float32)
        m=cv2.getRotationMatrix2D((159.5,89.5),7.,1.03)
        b=transform(a,m)
        b[40:76]+=[19,-5]
        out,_=reference_model(a,b,(180,320),None,None,lambda a,b:{})
        self.assertEqual(out['chosen']['name'],'similarity')
        self.assertGreater(out['validation_count'],20)
        np.testing.assert_allclose(out['chosen']['matrix'],m,atol=1e-3)

    def test_pair_schedule_keeps_actual_variable_clock_and_window(self):
        pts=[29540,29610,29660,29720,29790,29840,29920,29980,30020,30077,30117,30153,30224]
        rows=[{'pts':p,'seconds':p/1000} for p in pts]
        result=comparison_plan(rows,'scale')
        self.assertIn((6,7),result['adjacent'])
        self.assertNotIn((7,8),result['adjacent'])
        self.assertTrue(all(pts[a]//30000==pts[b]//30000 for pairs in result.values() for a,b in pairs))
        self.assertIn((8,12),result['near'])

    def test_actual_encoded_pan_ownership(self):
        spec=next(s for s in specs() if s['name']=='cr02-pan-0')
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            with patch.object(legacy,'frames',render):
                legacy.generate(base,spec)
            path=base/'media'/spec['name']/'source.mp4'
            video,clock=legacy.probe(path)
            self.assertEqual(video['time_base'],'1/1000')
            rubric=read(base/'rubric'/f'{spec["name"]}.json')
            begin,end=rubric['frames'][0],rubric['frames'][-1]
            self.assertEqual(len(clock),49)
            m0,m1=(np.asarray(frame['affines'][0]) for frame in (begin,end))
            np.testing.assert_allclose(m1[:,2]-m0[:,2],[19.,-7.])
            labels=owner_masks(end,sprite_sizes(spec),(180,320))
            self.assertEqual(np.bincount(labels.ravel(),minlength=5).tolist(),end['visible_areas'])
            self.assertTrue(rubric['review_rgb_sha256'])


if __name__=='__main__':
    unittest.main()
