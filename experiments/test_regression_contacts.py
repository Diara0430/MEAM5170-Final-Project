"""Check window boundaries, multiple-contact accounting and empty-contact semantics."""
import unittest
from experiments.analyze_regression_contacts import metrics


class RegressionContactTests(unittest.TestCase):
    def test_weighted_metrics_and_boundary(self):
        def row(t,force,sep,x):
            return dict(ms=str(t),group='middle',normal_N=str(force),separating_m_s=str(sep),
                        tangent_m_s='2',object_x_m=str(x),object_y_m='0',object_z_m='0')
        rows=[row(200,2,1,.01),row(200,1,-2,.04),row(240,5,99,.1)]
        result=metrics(rows,'middle',200,240)
        self.assertEqual(result['point_steps'],2)
        self.assertEqual(result['loaded_steps'],1)
        self.assertAlmostEqual(result['scalar_impulse_Ns'],.006)
        self.assertAlmostEqual(result['separation_m_s'],0.)
        self.assertAlmostEqual(result['x_mm'],20.)
        self.assertIsNone(metrics(rows,'ring',200,240)['separation_m_s'])


if __name__=='__main__': unittest.main()
