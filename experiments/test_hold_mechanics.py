import unittest
from experiments.analyze_hold_mechanics import describe


class HoldMechanicsTests(unittest.TestCase):
    def test_window_boundaries_and_missing_friction(self):
        def row(t,count,load,speed,ratio):
            return {'ms':str(t),'middle_contacts':str(count),'middle_normal_N':str(load),
                    'middle_tangent_weighted_m_s':str(speed),'middle_friction_ratio_max':str(ratio)}
        rows=[row(300,1,2,.1,.5),row(302,1,4,.3,''),row(304,0,0,'',''),row(800,1,7,9,1)]
        result=describe(rows,'middle',300,800)
        self.assertEqual(result['sampled_steps'],3);self.assertEqual(result['loaded_steps'],2)
        self.assertAlmostEqual(result['mean_normal_N'],3.)
        self.assertAlmostEqual(result['tangent_median_m_s'],.2)
        self.assertEqual(result['friction_ratio_valid_steps'],1)
        self.assertAlmostEqual(result['friction_ratio_p95'],.5)
        empty=describe(rows,'middle',900,1000)
        self.assertIsNone(empty['mean_normal_N']);self.assertIsNone(empty['tangent_p95_m_s'])


if __name__=='__main__':unittest.main()
