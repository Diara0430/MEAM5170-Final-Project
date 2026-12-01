"""Catch-point and heel-pitch patches (needs MuJoCo)."""
import unittest

import numpy as np

from controllers.catch_geometry import catch_geometry, heel_rotation
from controllers.catching_mpc import CatchingMPC
from controllers.contact_preview import ContactPreviewFilter
from controllers.intercept_planner import InterceptPlanner
from experiments.intercept_tracking import initial
from scene_setup.scene import build_scene


class CatchGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_scene("box")
        cls.data = initial(cls.model)

    def test_heel_rises(self):
        palm = self.data.body("hand/palm_lower").xmat.reshape(3, 3)   # palm +z points down here
        heel = np.array([-.1, 0., 0.])
        tilted = palm @ heel_rotation(10.)
        self.assertGreater((tilted @ heel)[2], (palm @ heel)[2] + .01)
        self.assertAlmostEqual(np.degrees(np.arccos(np.clip(np.trace(heel_rotation(10.))/2 - .5, -1, 1))), 10.)

    def test_patches_apply_only_inside_context(self):
        base = InterceptPlanner(self.model, self.data)
        with catch_geometry((-20., 15.), 8.):
            shifted = InterceptPlanner(self.model, self.data)
            mpc = CatchingMPC(self.model, self.data, 0.)
            preview = ContactPreviewFilter(self.model, None, True)
        np.testing.assert_allclose(shifted.local_capture - base.local_capture, [-.02, .015, 0.])
        self.assertAlmostEqual(shifted.reach_bound - base.reach_bound, np.hypot(.02, .015))
        np.testing.assert_allclose(preview.offset, [-.02, -.04, -.08])
        np.testing.assert_allclose(mpc.checker.local_capture, shifted.local_capture)
        home = self.data.body("hand/palm_lower").xmat.reshape(3, 3)
        np.testing.assert_allclose(mpc.orientation, home @ heel_rotation(8.))
        np.testing.assert_allclose(InterceptPlanner(self.model, self.data).local_capture, base.local_capture)

    def test_invalid(self):
        for kwargs in (dict(capture_offset_mm=(np.nan, 0.)), dict(heel_pitch_deg=45.), dict(capture_offset_mm=(1., 2., 3.))):
            with self.assertRaises(ValueError):
                with catch_geometry(**kwargs):
                    pass


if __name__ == "__main__":
    unittest.main()
