"""Best-effort fallback of CatchingMPC and the cached OSQP backend (needs MuJoCo)."""
import unittest

import mujoco
import numpy as np

from controllers.catching_mpc import CatchingMPC
from controllers.qp import ALGEBRA, new_solver
from experiments.active_ball_catch import hold_plan
from experiments.intercept_tracking import initial
from scene_setup.scene import build_scene


class QpHelperTest(unittest.TestCase):
    def test_backend_resolved_once(self):
        self.assertEqual(new_solver().algebra, ALGEBRA)


class FallbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_scene("ball")
        cls.data = initial(cls.model)

    def planner(self, tolerance):
        return CatchingMPC(self.model, self.data, acceleration_limit=3., fallback_tolerance=tolerance)

    def capture(self, mpc):
        palm = self.data.body(mpc.checker.palm)
        return palm.xpos + palm.xmat.reshape(3, 3) @ mpc.checker.local_capture

    def solve(self, mpc, offset):
        # A ball falling straight onto a point displaced from the palm, 0.30 s from now.
        duration = .30
        target = self.capture(mpc) + offset
        flight = duration + mpc.period
        velocity = np.array([0., 0., -3.])
        position = target - velocity * flight - .5 * self.model.opt.gravity * flight**2
        return mpc.solve(self.data, position, velocity, 0., hold_plan(self.model, self.data),
                         durations=(duration,))

    def test_rejects_tolerance_not_above_terminal_bound(self):
        for bad in (.005, .001, np.inf, np.nan):
            with self.assertRaises(ValueError):
                self.planner(bad)

    def test_default_planner_unchanged_when_reachable(self):
        exact, info = self.solve(self.planner(None), np.zeros(3))
        self.assertIsNotNone(exact)
        self.assertFalse(exact.fallback)
        self.assertEqual(info["fallback"], 0)

    def test_fallback_only_when_exact_intercept_infeasible(self):
        offset = np.array([.12, 0., 0.])    # too far to reach in 0.3 s at 3 rad/s^2
        exact, _ = self.solve(self.planner(None), offset)
        self.assertIsNone(exact)
        mpc = self.planner(.08)
        plan, info = self.solve(mpc, offset)
        self.assertIsNotNone(plan)
        self.assertTrue(plan.fallback)
        self.assertEqual(info["fallback"], 1)
        self.assertEqual(mpc.rejections["fallback_used"], 1)
        # The fallback moves the palm toward the ball.
        end_q, _, _ = plan.reference(plan.intercept_time)
        probe = type(self.data)(self.model)
        probe.qpos[:] = self.data.qpos
        probe.qpos[mpc.checker.qadr] = end_q
        mujoco.mj_forward(self.model, probe)
        palm = probe.body(mpc.checker.palm)
        end = palm.xpos + palm.xmat.reshape(3, 3) @ mpc.checker.local_capture
        start = self.capture(mpc)
        self.assertLess(np.linalg.norm(end - (start + offset)), np.linalg.norm(offset) - .02)


if __name__ == "__main__":
    unittest.main()
