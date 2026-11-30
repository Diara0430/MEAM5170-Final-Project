"""Check the experimental proximal timing hook and unchanged baseline."""
import unittest
import mujoco
import numpy as np
from controllers.hand import LeapHand
from controllers.proximal_cushion import ProximalCushionClosure
from controllers.proximal_speed import ProximalSpeedClosure
from scene_setup.scene import build_scene


class ProximalSpeedTests(unittest.TestCase):
    def setUp(self):
        self.m=build_scene('box');self.hand=LeapHand(self.m)

    def test_multiplier_one_matches_prior_controller(self):
        a=ProximalCushionClosure(self.m,self.hand,scale=1.)
        b=ProximalSpeedClosure(self.m,self.hand,scale=1.,duration_multiplier=1.)
        da=mujoco.MjData(self.m);db=mujoco.MjData(self.m)
        mujoco.mj_forward(self.m,da);mujoco.mj_forward(self.m,db)
        a.prepare(self.m,da,0.,.5);b.prepare(self.m,db,0.,.5)
        a.command(self.m,da,.07);b.command(self.m,db,.07)
        np.testing.assert_allclose(da.ctrl,db.ctrl,rtol=0.,atol=1e-12)
        np.testing.assert_allclose(a.shape,b.shape,rtol=0.,atol=1e-12)

    def test_only_intended_shapes_and_index_duration_change(self):
        a=ProximalSpeedClosure(self.m,self.hand,duration_multiplier=1.)
        b=ProximalSpeedClosure(self.m,self.hand,duration_multiplier=2.)
        da=mujoco.MjData(self.m);db=mujoco.MjData(self.m)
        mujoco.mj_forward(self.m,da);mujoco.mj_forward(self.m,db)
        a.prepare(self.m,da,0.,.5);b.prepare(self.m,db,0.,.5)
        a.command(self.m,da,.07);b.command(self.m,db,.07)
        other=[i for i in range(16) if i not in (5,9)]
        np.testing.assert_allclose(a.shape[other],b.shape[other],atol=1e-12,rtol=0.)
        self.assertTrue(np.all(b.shape[[5,9]] < a.shape[[5,9]]))
        self.assertEqual(b.cage_config.index_duration,2*a.cage_config.index_duration)

    def test_invalid_multiplier(self):
        for value in (0.,.5,3.1,float('nan')):
            with self.assertRaises(ValueError):ProximalSpeedClosure(self.m,self.hand,duration_multiplier=value)


if __name__=='__main__':unittest.main()
