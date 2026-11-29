"""Check contact gating, actuator torque calculation and shadow no-op."""
import unittest
from unittest.mock import patch
import mujoco
import numpy as np
from controllers.early_contact_softening import EarlyContactSoftening
from controllers.hand import LeapHand
from controllers.proximal_cushion import ProximalCushionClosure
from scene_setup.scene import build_scene


class EarlySofteningTest(unittest.TestCase):
    def test_only_loaded_finger_is_limited_and_shadow_does_not_apply(self):
        model=build_scene('box');hand=LeapHand(model)
        def baseline(self,m,d,elapsed):d.ctrl[hand.ids]=1.
        with patch.object(ProximalCushionClosure,'command',baseline,create=True):
            active=EarlyContactSoftening(model,hand);data=mujoco.MjData(model)
            active.support.loaded={1}
            for _ in range(5):active.command(model,data,.05)
            tau=active.prox_kp*(data.ctrl[active.actuator]-data.qpos[active.prox_qadr])-active.prox_kd*data.qvel[active.prox_dofs]
            self.assertAlmostEqual(active.mix[0],1.)
            self.assertLessEqual(tau[0],.35+1e-9)
            self.assertAlmostEqual(data.ctrl[active.actuator[1]],1.)
            self.assertGreater(active.applied_steps,0)
            shadow=EarlyContactSoftening(model,hand,shadow=True);d2=mujoco.MjData(model);shadow.support.loaded={1}
            for _ in range(5):shadow.command(model,d2,.05)
            np.testing.assert_allclose(d2.ctrl[hand.ids],1.)
            self.assertEqual(shadow.applied_steps,0)
            self.assertGreater(shadow.gated_steps,0)

    def test_gate_recovers_and_goals_are_unchanged(self):
        model=build_scene('box');hand=LeapHand(model);original=hand.closed.copy()
        def baseline(self,m,d,elapsed):d.ctrl[hand.ids]=1.
        with patch.object(ProximalCushionClosure,'command',baseline,create=True):
            obj=EarlyContactSoftening(model,hand);data=mujoco.MjData(model);obj.support.loaded={1,2}
            for _ in range(5):obj.command(model,data,.05)
            for _ in range(20):obj.command(model,data,.20)
        np.testing.assert_allclose(obj.mix,0.,atol=1e-12)
        np.testing.assert_array_equal(obj.hand.closed,original)
        np.testing.assert_array_equal(hand.closed,original)
        with self.assertRaises(ValueError):EarlyContactSoftening(model,hand,scale=.75)

    def test_real_parent_closure_runs_with_unmodified_gain_shapes(self):
        model=build_scene('box');hand=LeapHand(model);data=mujoco.MjData(model)
        data.joint('flight').qpos[:]=[4,4,4,1,0,0,0]
        mujoco.mj_forward(model,data)
        obj=EarlyContactSoftening(model,hand)
        obj.prepare(model,data,0.,.5)
        obj.command(model,data,0.)
        self.assertEqual(obj.kp.shape,(4,))
        self.assertEqual(obj.prox_kp.shape,(2,))
        self.assertTrue(np.isfinite(data.ctrl).all())


if __name__=='__main__':unittest.main()
