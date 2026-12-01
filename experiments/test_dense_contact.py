"""Verify discrete integration and missing-contact accounting."""
import unittest
from experiments.analyze_dense_contact import summarize


def row(t, speed, ratio=''):
    return {'ms':str(t),'middle_tangent_weighted_m_s':str(speed),
            'middle_friction_ratio_max':str(ratio)}


class DenseContactTests(unittest.TestCase):
    def test_exposure_and_missing_samples(self):
        result=summarize([row(0,.001,.95),row(2,'',''),row(4,.003,.5),row(6,.5,1)],
                         'middle',0,6)
        self.assertEqual(result['sampled_steps'],3)
        self.assertEqual(result['loaded_steps'],2)
        self.assertAlmostEqual(result['weighted_tangent_exposure_mm'],.008)
        self.assertAlmostEqual(result['weighted_speed_median_mm_s'],2.)
        self.assertEqual(result['ratio_at_least_09_steps'],1)

    def test_missing_time_step_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize([row(0,.01),row(4,.01)],'middle',0,6)


if __name__=='__main__':
    unittest.main()
