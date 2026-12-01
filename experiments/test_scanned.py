"""Scanned objects, thickness and the pose-based in-palm shift (needs MuJoCo)."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from controllers.aperture_closure import ApertureClosure, object_thickness
from controllers.hand import LeapHand
from controllers.rigid_rotation import InPalmShift
from experiments.scanned_study import DEV, TEST
from scene_setup.scene import SCANNED_SHAPES, build_scene


class Track:
    def __init__(self, rotation):
        self.rotation = rotation

    def at(self, stamp):
        return self.rotation


class ScannedTest(unittest.TestCase):
    def test_objects_and_split(self):
        self.assertEqual(len(SCANNED_SHAPES), 16)
        self.assertEqual(sorted(DEV + TEST), sorted(SCANNED_SHAPES))
        self.assertFalse(set(DEV) & set(TEST))
        model = build_scene("scan_dipper")
        self.assertAlmostEqual(float(model.body_mass[model.body("projectile").id]), .06, places=6)
        self.assertLess(object_thickness(model), .02)

    def test_thickness_primitives(self):
        self.assertAlmostEqual(object_thickness(build_scene("ball")), .05)
        self.assertAlmostEqual(object_thickness(build_scene("box")), .034)

    def test_aperture_is_nominal_for_thick_objects(self):
        model = build_scene("ball")
        self.assertEqual(ApertureClosure(model, LeapHand(model)).alpha, 0.)

    def test_in_palm_shift(self):
        model = build_scene("scan_dipper")              # 70 mm long along its own long axis
        observer = SimpleNamespace(preview_rotation=Track(Rotation.identity()))
        shift = InPalmShift(model, observer, limit=.015)
        palm = np.eye(3)
        point = np.zeros(3)
        normal = palm[:, 2]
        base = shift.support(Rotation.identity(), -normal) - .025
        long_axis = int(np.argmax([shift.support(Rotation.identity(), e) for e in np.eye(3)]))
        # Long axis along palm x: heel extent ~35 mm -> capped 15 mm shift towards the fingers.
        palm_long = np.roll(np.eye(3), long_axis, axis=1)
        out = shift.adjust_target(point, palm_long[:, 2], 0., orientation=palm_long)
        heel = shift.support(Rotation.identity(), -palm_long[:, 0])
        expected = min(.015, max(0., heel - .025))
        self.assertAlmostEqual(shift.palm_shifts[-1], expected, places=9)
        # Without the palm orientation it behaves exactly like SupportExtent.
        np.testing.assert_allclose(shift.adjust_target(point, normal, 0.), point + base * normal)


if __name__ == "__main__":
    unittest.main()
