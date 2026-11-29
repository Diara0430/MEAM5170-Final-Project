"""Focused checks of the surface projection used by the forecasting audit."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.surface_forecast import closest_surface


class SurfaceProjectionTest(unittest.TestCase):
    def test_inside_chooses_nearest_face(self):
        point = closest_surface([0, 0, 0], [0, 0, 0], Rotation.identity(), [.032, .021, .017])
        np.testing.assert_allclose(point, [0, 0, .017], atol=1e-12)

    def test_outside_clamps_to_corner(self):
        point = closest_surface([.1, .1, .1], [0, 0, 0], Rotation.identity(), [.032, .021, .017])
        np.testing.assert_allclose(point, [.032, .021, .017], atol=1e-12)

    def test_rotated_and_translated_box(self):
        center = np.array([1., 2., 3.])
        rotation = Rotation.from_euler('z', 90, degrees=True)
        point = closest_surface(center+[0, .1, 0], center, rotation, [.032, .021, .017])
        np.testing.assert_allclose(point, center+[0, .032, 0], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
