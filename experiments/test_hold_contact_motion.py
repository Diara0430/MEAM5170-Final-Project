import unittest
from experiments.analyze_hold_contact_motion import summarize


class HoldContactMotionTests(unittest.TestCase):
    def test_window_time_alignment_and_missing_contact(self):
        motion=[{'ms':'800','middle_tangent_weighted_m_s':'0.004'},
                {'ms':'810','middle_tangent_weighted_m_s':''},
                {'ms':'820','middle_tangent_weighted_m_s':'0.006'},
                {'ms':'830','middle_tangent_weighted_m_s':'0.5'}]
        points=[{'ms':'800','group':'1','obj_z_mm':'2'},
                {'ms':'820','group':'1','obj_z_mm':'4'},
                {'ms':'800','group':'2','obj_z_mm':'100'}]
        frames=[{'ms':'802','rotation_deg':'10'},{'ms':'822','rotation_deg':'12'},
                {'ms':'832','rotation_deg':'99'}]
        result=summarize(motion,points,frames,800,830)
        self.assertEqual(result['sample_count'],3)
        self.assertEqual(result['loaded_samples'],2)
        self.assertAlmostEqual(result['tangent_median_mm_s'],5.)
        self.assertAlmostEqual(result['point_z_median_mm'],3.)
        self.assertEqual(result['max_relative_rotation_deg'],12.)


if __name__=='__main__':
    unittest.main()
