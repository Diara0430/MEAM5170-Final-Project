"""Check bounded, per-digit, shadow-safe experimental phase feedback."""
import unittest
import mujoco
import numpy as np
from controllers.contact_phase_closure import ContactPhaseClosure
from controllers.hand import LeapHand
from controllers.proximal_cushion import ProximalCushionClosure
from scene_setup.scene import build_scene


class ContactPhaseTests(unittest.TestCase):
    def make(self,shadow=False):
        m=build_scene('box');return ContactPhaseClosure(m,LeapHand(m),shadow=shadow)

    @staticmethod
    def advance(c, t, loaded, holding=False):
        c.support.loaded=set(loaded);c.support.holding=holding
        c.shape[:]=42.;c.shape_velocity[:]=43.;c.shape_acceleration[:]=44.
        c.adjust_shape_reference(t)

    def test_loaded_digit_bounded_and_other_digit_unchanged(self):
        c=self.make();self.advance(c,0.,[])
        for i in range(1,151):self.advance(c,i*.002,[1])
        self.assertGreater(c.max_delay[0],.015)
        self.assertLessEqual(c.max_delay[0],.0400000001)
        self.assertAlmostEqual(c.max_delay[1],0.,places=10)
        self.assertEqual(c.spent.tolist(),[True,False])
        self.assertEqual(c.shape[4],42.)
        self.assertAlmostEqual(c.shape[9],c.hand.closed[9])
        self.assertGreater(c.gated_steps,0)

    def test_opposition_disables_new_delay(self):
        c=self.make();self.advance(c,0.,[])
        for i in range(1,101):self.advance(c,i*.002,[1,2],holding=True)
        np.testing.assert_allclose(c.max_delay,0.,atol=1e-10)
        self.assertEqual(c.gated_steps,0)

    def test_shadow_observes_without_changing_shape(self):
        c=self.make(shadow=True);self.advance(c,0.,[])
        for i in range(1,51):self.advance(c,i*.002,[1])
        self.assertGreater(c.gated_steps,0)
        self.assertEqual(c.modified_steps,0)
        np.testing.assert_array_equal(c.shape,np.full(16,42.))
        np.testing.assert_array_equal(c.shape_velocity,np.full(16,43.))

    def test_unloaded_commands_match_original(self):
        m=build_scene('box');hand=LeapHand(m)
        a=ProximalCushionClosure(m,hand,scale=1.);b=ContactPhaseClosure(m,hand)
        da=mujoco.MjData(m);db=mujoco.MjData(m)
        mujoco.mj_forward(m,da);mujoco.mj_forward(m,db)
        a.prepare(m,da,0.,.5);b.prepare(m,db,0.,.5)
        for elapsed in np.arange(0.,.181,.002):
            a.command(m,da,float(elapsed));b.command(m,db,float(elapsed))
            np.testing.assert_allclose(da.ctrl,db.ctrl,atol=1e-10,rtol=0.)


if __name__=='__main__':unittest.main()
