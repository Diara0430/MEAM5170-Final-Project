"""Drift-feedback palm tilt (needs MuJoCo)."""
import unittest

import mujoco
import numpy as np

from controllers.palm_balance import PalmBalanceFilter
from experiments.intercept_tracking import initial
from scene_setup.scene import build_scene


class Observer:
    estimate = None
    preview_rotation = None


class Hold:
    def __init__(self, q):
        self.q = q

    def reference(self, t):
        return self.q, np.zeros(7), np.zeros(7)


class PalmBalanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_scene("box")
        cls.data = initial(cls.model)

    def make(self, **kwargs):
        return PalmBalanceFilter(self.model, Observer(), True, fast=True, refine=True, **kwargs)

    def test_invalid_parameters(self):
        for kwargs in (dict(kp=-1.), dict(max_tilt_deg=0.), dict(max_tilt_deg=60.), dict(speed=0.),
                       dict(acceleration=5.), dict(kd=np.nan)):
            with self.assertRaises(ValueError):
                self.make(**kwargs)

    def test_actuator_gains_not_overwritten(self):
        f = self.make(kp=3., kd=.5)
        self.assertTrue(np.all(f.kp > 10.))           # position-actuator gains of the arm

    def place(self, data, offset):
        palm = data.body("hand/palm_lower")
        rotation = palm.xmat.reshape(3, 3)
        data.joint("flight").qpos[:3] = palm.xpos + rotation @ (np.array([0., -.055, -.08]) + offset)
        mujoco.mj_forward(self.model, data)

    def test_tilt_moves_gravity_against_drift(self):
        f = self.make(kd=0.)
        data = mujoco.MjData(self.model)
        mujoco.mj_copyData(data, self.model, self.data)
        mujoco.mj_forward(self.model, data)
        q0 = data.qpos[f.qadr].copy()
        self.place(data, np.zeros(3))
        f.balance_reference(data, Hold(q0), 0.)
        self.place(data, np.array([.02, 0., 0.]))     # object 20 mm along palm +x
        for _ in range(40):
            ref = f.balance_reference(data, Hold(q0), 0.)
        view = mujoco.MjData(self.model)
        mujoco.mj_copyData(view, self.model, data)
        view.qpos[f.qadr] = ref.q
        mujoco.mj_kinematics(self.model, view)
        rotation = view.body("hand/palm_lower").xmat.reshape(3, 3)
        g_palm = rotation.T @ f.gravity
        self.assertLess(g_palm[0] - f.state["g0"][0], -1e-3)   # gravity now pulls back along -x
        self.assertLessEqual(np.max(np.abs(ref.v)), f.speed + 1e-12)
        self.assertLessEqual(np.max(np.abs(ref.a)), f.acceleration + 1e-9)

    def test_shadow_and_inactive_leave_plan_unchanged(self):
        seen = []
        parent = PalmBalanceFilter.__mro__[1].command
        PalmBalanceFilter.__mro__[1].command = lambda self, data, plan, t: seen.append(plan)
        try:
            data = mujoco.MjData(self.model)
            mujoco.mj_copyData(data, self.model, self.data)
            mujoco.mj_forward(self.model, data)
            plan = Hold(data.qpos[:7].copy())
            f = self.make(shadow=True)
            f.bind_hand_context(None, None, None, 0., True, True, None)
            f.command(data, plan, .5)
            g = self.make()
            g.bind_hand_context(None, None, None, 0., True, True, None)
            g.command(data, plan, .1)                     # before start_s
            g.command(data, plan, .5)
        finally:
            PalmBalanceFilter.__mro__[1].command = parent
        self.assertIs(seen[0], plan)
        self.assertEqual(f.active_steps, 1)
        self.assertIs(seen[1], plan)
        self.assertIsNot(seen[2], plan)


if __name__ == "__main__":
    unittest.main()
