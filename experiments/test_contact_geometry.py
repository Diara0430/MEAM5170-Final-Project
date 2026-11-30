"""Tests for contact sign and force-weighted window accounting."""
import unittest
from experiments.contact_geometry_audit import separating_speed
from experiments.analyze_contact_geometry import summarize


class ContactGeometryTests(unittest.TestCase):
    def test_separation_sign_for_both_geom_orders(self):
        self.assertAlmostEqual(separating_speed([1,0,0],[1,0,0],True),1.)
        self.assertAlmostEqual(separating_speed([1,0,0],[-1,0,0],False),1.)
        self.assertAlmostEqual(separating_speed([-1,0,0],[1,0,0],True),-1.)

    def test_impulse_weighted_velocity_and_empty_group(self):
        rows=[dict(ms='100',group='middle',normal_N='2',separating_m_s='1',tangent_m_s='2',object_x_m='0',object_y_m='0',object_z_m='0'),
              dict(ms='102',group='middle',normal_N='1',separating_m_s='-2',tangent_m_s='5',object_x_m='3',object_y_m='0',object_z_m='0'),
              dict(ms='180',group='middle',normal_N='9',separating_m_s='0',tangent_m_s='0',object_x_m='0',object_y_m='0',object_z_m='0')]
        result=summarize(rows,100,180,'middle')
        self.assertEqual(result['samples'],2)
        self.assertAlmostEqual(result['impulse_Ns'],.006)
        self.assertAlmostEqual(result['mean_separating_m_s'],0.)
        self.assertAlmostEqual(result['mean_tangent_m_s'],3.)
        self.assertAlmostEqual(result['mean_object_x_m'],1.)
        self.assertEqual(summarize(rows,100,180,'ring')['samples'],0)


if __name__=='__main__': unittest.main()
