"""Physical checks for the static hold-tilt score."""

import unittest
import numpy as np
from experiments.hold_tilt_shadow import candidate_scores, load_factor


class HoldTiltShadowTests(unittest.TestCase):
    def test_contact_manifold_does_not_multiply_group_budget(self):
        contact = (-1, np.zeros(3), np.eye(3), np.ones(2))
        args = (np.array([-10., 0., 0.]), .1, .04, .5)
        self.assertAlmostEqual(load_factor([contact], *args), 3.)
        self.assertAlmostEqual(load_factor([contact]*4, *args), 3.)

    def test_force_without_moment_balance_is_infeasible(self):
        contact = (-1, np.array([0., .03, 0.]), np.eye(3), np.ones(2))
        self.assertAlmostEqual(load_factor([contact], [-10., 0., 0.], .1, .04, 1.), 0.)

    def test_half_friction_rejects_tilt_supported_by_nominal_friction(self):
        contact = (-1, np.zeros(3), np.eye(3), np.full(2, .2))
        scores = list(candidate_scores([contact], np.eye(3), np.array([-10., 0., 0.]), .1, .04))
        tilted = next(row for row in scores if row["palm_y_deg"] == 10)
        self.assertAlmostEqual(tilted["load_factor_half_mu"], 0.)
        self.assertGreater(tilted["load_factor_nominal_mu"], 1.)
