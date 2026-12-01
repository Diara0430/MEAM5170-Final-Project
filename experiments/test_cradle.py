"""Post-catch cradle reference (needs MuJoCo)."""
import unittest

import mujoco
import numpy as np

from controllers.cradle import CradleFollowThrough
from controllers.follow_through import FollowThrough
from experiments.intercept_tracking import initial
from scene_setup.scene import build_scene


class CradleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_scene("box")
        cls.data = initial(cls.model)
        cls.q = np.array([cls.data.joint(f"joint{i}").qpos[0] for i in range(1, 8)])

    def palm_after(self, dq):
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.data.qpos
        for i in range(7):
            data.joint(f"joint{i + 1}").qpos[0] = self.q[i] + dq[i]
        mujoco.mj_forward(self.model, data)
        return data.body("hand/palm_lower")

    def test_zero_motion_is_follow_through(self):
        cradle = CradleFollowThrough(model=self.model, tilt=0., push=0.)
        v = np.full(7, .2)
        a, b = cradle.reference_from_state(1., self.q, v), FollowThrough().reference_from_state(1., self.q, v)
        for t in (1., 1.1, 1.5):
            for x, y in zip(a.reference(t), b.reference(t)):
                np.testing.assert_allclose(x, y)

    def test_direction_and_limits(self):
        cradle = CradleFollowThrough(model=self.model, tilt=.15, push=.03)
        palm0 = self.data.body("hand/palm_lower")
        before_fingers_z = palm0.xmat.reshape(3, 3)[2, 0]
        before_x = palm0.xpos.copy()
        heel = -palm0.xmat.reshape(3, 3)[:, 0]
        palm1 = self.palm_after(cradle.offset(self.q))
        self.assertLess(palm1.xmat.reshape(3, 3)[2, 0], before_fingers_z - .1)   # finger end down
        self.assertGreater((palm1.xpos - before_x)[:2] @ heel[:2], .01)           # palm forward
        ref = cradle.reference_from_state(1., self.q, np.zeros(7))
        accel = max(np.abs(ref.reference(t)[2]).max() for t in np.linspace(1., 3., 2001))
        self.assertLessEqual(accel, 3. + 1e-6)
        np.testing.assert_allclose(ref.reference(10.)[0], self.q + cradle.offset(self.q), atol=1e-9)

    def test_needs_model(self):
        with self.assertRaises(ValueError):
            CradleFollowThrough()


if __name__ == "__main__":
    unittest.main()
