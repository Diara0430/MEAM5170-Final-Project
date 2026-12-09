import unittest
from unittest.mock import patch
import mujoco
import numpy as np
from controllers.hand import LeapHand
from controllers.hold_tactile_reference import HoldTactileReference, normal_force_deficit
from controllers.lead_closure import LeadClosure
from scene_setup.scene import build_scene


class HoldTactileReferenceTest(unittest.TestCase):
    def test_friction_margin_deficit(self):
        self.assertEqual(normal_force_deficit(2.,.5,1.),0.)
        self.assertAlmostEqual(normal_force_deficit(1.,.7,1.,.7),0.)
        self.assertAlmostEqual(normal_force_deficit(1.,1.4,1.,.7),1.)
        with self.assertRaises(ValueError):normal_force_deficit(1.,1.,0.)

    def test_upper_bound_requires_explicit_opt_in(self):
        model=build_scene('box');hand=LeapHand(model)
        with self.assertRaises(ValueError):HoldTactileReference(model,hand)
        hand_control=HoldTactileReference(model,hand,upper_bound=True)
        self.assertEqual(len(hand_control.ids),4)
        self.assertEqual(len(hand_control._tac_ids),16)

    def test_inactive_force_ranges_do_not_zero_nominal_torque(self):
        model=build_scene('box');hand=LeapHand(model);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        control=HoldTactileReference(model,hand,upper_bound=True);control.contact_detected(0.);data.time=1.
        self.assertFalse(np.any(model.actuator_forcelimited[hand.ids]))
        q=data.qpos[control._tac_qadr].copy();target=np.clip(q+.1,hand.limits[:,0],hand.limits[:,1])
        def original(self, model, data, elapsed):data.ctrl[hand.ids]=target
        with patch.object(LeadClosure,'command',new=original):control.command(model,data,0.)
        np.testing.assert_allclose(data.ctrl[hand.ids],target,atol=1e-12)

    def test_active_force_range_is_respected(self):
        model=build_scene('box');hand=LeapHand(model);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        control=HoldTactileReference(model,hand,upper_bound=True);control.contact_detected(0.);data.time=1.
        model.actuator_forcelimited[hand.ids]=True;model.actuator_forcerange[hand.ids]=[-.01,.01]
        q=data.qpos[control._tac_qadr].copy();target=np.clip(q+.1,hand.limits[:,0],hand.limits[:,1])
        def original(self, model, data, elapsed):data.ctrl[hand.ids]=target
        with patch.object(LeadClosure,'command',new=original):control.command(model,data,0.)
        torque=control._tac_kp*(data.ctrl[hand.ids]-q)
        self.assertTrue(np.all(np.abs(torque)<=.01+1e-10))


if __name__=='__main__':unittest.main()
