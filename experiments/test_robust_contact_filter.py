"""Scenario construction of the robust first-contact arm filter (needs MuJoCo)."""
import unittest

import mujoco
import numpy as np

from controllers.robust_contact_filter import RobustContactFilter, TightenedContactFilter
from experiments.intercept_tracking import initial
from scene_setup.scene import build_scene


class Observer:
    estimate = None
    preview_rotation = None


class RobustFilterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_scene("box")
        cls.data = initial(cls.model)

    def make(self, **kwargs):
        return RobustContactFilter(self.model, Observer(), True, fast=True, refine=True, **kwargs)

    def test_invalid_arguments(self):
        for kwargs in (dict(shift_m=-.001), dict(tilt_deg=np.nan), dict(aggregate="median")):
            with self.assertRaises(ValueError):
                self.make(**kwargs)

    def test_scenarios_shift_along_relative_approach_and_tilt(self):
        f = self.make(shift_m=.006, tilt_deg=4.)
        view = mujoco.MjData(self.model)
        mujoco.mj_copyData(view, self.model, self.data)
        palm = view.body(f.palm)
        capture = palm.xpos + palm.xmat.reshape(3, 3) @ f.offset
        view.joint("flight").qpos[:3] = capture + [0., 0., .05]
        view.joint("flight").qvel[:3] = [0., 0., -4.]
        view.qvel[f.dofs] = 0.
        mujoco.mj_forward(self.model, view)
        offsets = f.scenario_offsets(view)
        self.assertEqual(len(offsets), 4)
        shifts = [s for s, r in offsets if r is None]
        np.testing.assert_allclose(shifts[0], [0., 0., -.006], atol=1e-9)
        np.testing.assert_allclose(shifts[1], [0., 0., .006], atol=1e-9)
        for _, tilt in offsets[2:]:
            self.assertAlmostEqual(np.rad2deg(tilt.magnitude()), 4., places=9)

    def test_weights(self):
        self.assertIsNone(self.make().weights)
        weights = self.make(aggregate="mean", nominal_weight=.6).weights
        self.assertEqual(len(weights), 5)
        self.assertAlmostEqual(sum(weights), 1.)
        self.assertAlmostEqual(weights[0], .6)

    def test_no_scenarios_outside_preview(self):
        f = self.make()
        self.assertIsNone(f.scenarios)
        self.assertEqual(f.robust_steps, 0)


class TightenedFilterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_scene("box")
        cls.data = initial(cls.model)

    def test_invalid_bound(self):
        for bad in (0., -1., 3.9, np.nan):
            with self.assertRaises(ValueError):
                TightenedContactFilter(self.model, Observer(), True, fast=True, refine=True, tight=bad)

    def test_bound_applies_only_to_preview_state_and_is_restored(self):
        f = TightenedContactFilter(self.model, Observer(), True, fast=True, refine=True, tight=2.5)
        seen = []
        parent = TightenedContactFilter.__mro__[1].apply_filter
        TightenedContactFilter.__mro__[1].apply_filter = lambda self, data, plan, t: seen.append(self.config.acceleration)
        try:
            f.apply_filter(self.data, None, 0.)
            f.apply_filter(f.robot_with_estimate, None, 0.)
        finally:
            TightenedContactFilter.__mro__[1].apply_filter = parent
        self.assertEqual(seen, [3.8, 2.5])
        self.assertEqual(f.config.acceleration, 3.8)
        self.assertEqual(f.tightened_steps, 1)


if __name__ == "__main__":
    unittest.main()
