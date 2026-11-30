"""Physics checks for the offline point-contact gravity diagnostic."""
import unittest
import numpy as np
from experiments.static_wrench_diagnostic import gravity_wrench


class StaticWrenchTests(unittest.TestCase):
    def setUp(self):
        self.g=np.array([0.,0.,-10.]);self.mass=.1;self.radius=.1
        self.bottom=dict(offset=np.zeros(3),basis=np.eye(3)[:,[2,0,1]],mu=np.array([.5,.5]))

    def solve(self,contacts,cap=2.,scale=1.):
        return gravity_wrench(contacts,self.mass,self.g,self.radius,cap,scale)

    def test_single_upward_support_at_com_balances_gravity(self):
        result=self.solve([self.bottom])
        self.assertEqual(result['status'],'solved')
        self.assertEqual(result['within_tolerance'],1)
        self.assertLess(result['force_residual_N'],1e-7)

    def test_normal_force_cap_changes_residual(self):
        result=self.solve([self.bottom],cap=.5)
        self.assertEqual(result['within_tolerance'],0)
        self.assertAlmostEqual(result['normalized_residual'],.5,places=7)

    def test_offset_contact_generates_unbalanced_moment(self):
        contact=dict(self.bottom,offset=np.array([.1,0.,0.]))
        self.assertGreater(self.solve([contact])['normalized_residual'],.3)

    def test_friction_allows_opposed_contacts_to_support_weight(self):
        plus=dict(offset=np.array([-.05,0.,0.]),basis=np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),mu=np.ones(2))
        minus=dict(offset=np.array([.05,0.,0.]),basis=np.array([[-1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),mu=np.ones(2))
        self.assertEqual(self.solve([plus,minus])['within_tolerance'],1)
        self.assertGreater(self.solve([plus,minus],scale=0.)['normalized_residual'],.99)

    def test_no_contact_and_invalid_basis(self):
        result=self.solve([]);self.assertEqual(result['status'],'no_loaded_contact')
        with self.assertRaises(ValueError):self.solve([dict(self.bottom,basis=np.zeros((3,3)))])


if __name__=='__main__':unittest.main()
