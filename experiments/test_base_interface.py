"""Base hand-off signal and final entry-point settings (numpy only, plus imports)."""
import unittest

import numpy as np

from controllers.ball_observer import BallEstimate
from controllers.base_interface import base_request

G = np.array([0., 0., -9.81])


class BaseInterfaceTest(unittest.TestCase):
    def estimate_through(self, point, when=1.):
        """Ballistic estimate at t=0 that passes ``point`` at ``when`` while descending."""
        velocity = np.array([1., 0., 2.])
        position = np.asarray(point) - velocity * when - .5 * G * when * when
        return BallEstimate(0., position, velocity, G)

    def test_inside_radius_needs_no_base(self):
        home = np.array([.4, 0., .6])
        request = base_request(self.estimate_through(home + [.10, 0., 0.]), home)
        self.assertFalse(request.needed)
        np.testing.assert_allclose(request.offset, [.10, 0., 0.], atol=1e-9)
        self.assertAlmostEqual(request.crossing_time, 1., places=9)

    def test_outside_radius_moves_only_the_excess(self):
        home = np.array([.4, 0., .6])
        request = base_request(self.estimate_through(home + [0., .30, 0.]), home, radius=.15)
        self.assertTrue(request.needed)
        np.testing.assert_allclose(request.displacement, [0., .15, 0.], atol=1e-9)

    def test_no_estimate_or_no_crossing(self):
        home = np.array([.4, 0., .6])
        self.assertIsNone(base_request(None, home))
        rising = BallEstimate(0., np.array([0., 0., 0.]), np.array([0., 0., 1.]), G)
        self.assertIsNone(base_request(rising, home + [0., 0., 5.]))
        with self.assertRaises(ValueError):
            base_request(self.estimate_through(home), home, radius=0.)

    def test_final_settings(self):
        from experiments.final_catch import SETTINGS
        self.assertEqual(SETTINGS["realizable"], dict(contact_detection_delay=.020,
                                                      post_contact_object="predictive", blind=True))
        self.assertEqual(SETTINGS["upper_bound"]["post_contact_object"], "truth")


if __name__ == "__main__":
    unittest.main()
