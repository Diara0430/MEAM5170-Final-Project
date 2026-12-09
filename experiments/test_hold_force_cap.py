import unittest
from unittest.mock import patch
import mujoco
import numpy as np
from controllers.hold_force_cap import HoldForceCapClosure, gravity_force_bound
from controllers.lead_closure import LeadClosure
from controllers.hand import LeapHand
from scene_setup.scene import build_scene


class HoldForceCapTest(unittest.TestCase):
    def test_force_bound_and_invalid_parameters(self):
        self.assertAlmostEqual(gravity_force_bound(.06,9.81,.8,2.,1.),1.6215)
        with self.assertRaises(ValueError):gravity_force_bound(.06,9.81,0.,2.,1.)
        with self.assertRaises(ValueError):gravity_force_bound(.06,9.81,.8,.5,1.)

    def test_initialization_does_not_replace_parent_controller_indices(self):
        model=build_scene('box');hand=LeapHand(model)
        controller=HoldForceCapClosure(model,hand)
        self.assertEqual(len(controller.ids),4)
        self.assertEqual(len(controller._cap_ids),16)
        self.assertIsNone(controller.detected_at)
        controller.contact_detected(1.)
        controller.contact_detected(2.)
        self.assertEqual(controller.detected_at,1.)

    def test_fully_ramped_torque_respects_kinematic_caps_at_rest(self):
        model=build_scene('box');hand=LeapHand(model);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        controller=HoldForceCapClosure(model,hand);controller.contact_detected(0.);data.time=1.
        def command(self, model, data, elapsed):
            data.ctrl[hand.ids]=hand.limits[:,1]
        with patch.object(LeadClosure,'command',new=command):
            controller.command(model,data,0.)
        caps=np.zeros(16);jac=np.empty((3,model.nv))
        for finger,body in enumerate(controller.tips):
            mujoco.mj_jac(model,data,jac,None,data.body(body).xpos,body)
            sl=slice(4*finger,4*finger+4)
            caps[sl]=controller.force_bound*np.linalg.norm(jac[:,controller._cap_dofs[sl]],axis=0)
        torque=controller._cap_kp*(data.ctrl[controller._cap_ids]-data.qpos[controller._cap_qadr])
        self.assertTrue(np.all(np.abs(torque)<=caps+1.e-10))


if __name__=='__main__':unittest.main()
