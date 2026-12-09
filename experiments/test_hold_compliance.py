import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from controllers.hold_compliance import HoldComplianceClosure, compliant_target
from controllers.lead_closure import LeadClosure


class HoldComplianceTest(unittest.TestCase):
    def test_reduced_proportional_gain_and_direction(self):
        q=np.array([.2,.5]); u=np.array([1.2,.1]); kp=np.array([10.,10.]); kd=np.array([1.,1.])
        result=compliant_target(q,np.zeros(2),u,kp,kd,.5)
        np.testing.assert_allclose(result,q+.5*(u-q))
        with self.assertRaises(ValueError):
            compliant_target(q,np.zeros(2),u,kp,kd,0.)

    def test_velocity_cannot_reverse_commanded_direction(self):
        q=np.array([.5,.5]);u=np.array([1.,0.])
        result=compliant_target(q,np.array([-100.,100.]),u,np.ones(2),np.ones(2),.5)
        np.testing.assert_array_less(np.minimum(q,u)-1.e-12,result)
        np.testing.assert_array_less(result,np.maximum(q,u)+1.e-12)

    def test_delayed_contact_and_smooth_ramp(self):
        hand=object.__new__(HoldComplianceClosure)
        hand.detected_at=None;hand.hold_delay=.15;hand.ramp_s=.08;hand.gain_scale=.5
        hand._hold_ids=np.array([0]);hand._hold_qadr=np.array([0]);hand._hold_dofs=np.array([0])
        hand._hold_kp=np.array([10.]);hand._hold_kd=np.array([1.]);hand._hold_limits=np.array([[-2.,2.]])
        data=SimpleNamespace(time=0.,qpos=np.array([0.]),qvel=np.array([0.]),ctrl=np.array([0.]))
        def original(self, model, d, elapsed):d.ctrl[0]=1.
        with patch.object(LeadClosure,'command',new=original):
            hand.command(None,data,0.)
            self.assertEqual(data.ctrl[0],1.)
            hand.contact_detected(1.)
            hand.contact_detected(2.)
            self.assertEqual(hand.detected_at,1.)
            data.time=1.15;hand.command(None,data,0.);self.assertAlmostEqual(data.ctrl[0],1.)
            data.time=1.19;hand.command(None,data,0.);self.assertAlmostEqual(data.ctrl[0],.75)
            data.time=1.23;hand.command(None,data,0.);self.assertAlmostEqual(data.ctrl[0],.5)


if __name__=='__main__':unittest.main()
