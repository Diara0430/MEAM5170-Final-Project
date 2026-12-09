import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from controllers.mobile_frames import to_base, to_world
from experiments.mobile_observed_catch import MobileCatchMPC
from experiments.wide_observed_catch import WideCatchMPC


class TestMobileFrames(unittest.TestCase):
    def test_ballistic_track_and_moving_cart_same_world_intercept(self):
        gravity = np.array([0., 0., -9.81])
        position = np.array([.7, .1, 1.8])
        velocity = np.array([-.2, .4, 1.])
        times = np.arange(8) * .02
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        recovered = []
        for t in times:
            world = position + velocity * t + .5 * gravity * t*t
            cart = np.array([.1 + t*t, -.2 + .3*t, .105])
            measured = to_base(world, cart, rotation)
            recovered.append(to_world(measured, cart, rotation))
        corrected = np.asarray(recovered) - .5 * times[:, None]**2 * gravity
        coefficients = np.linalg.lstsq(np.column_stack([np.ones_like(times), times]), corrected, rcond=None)[0]
        crossing_t = .5
        predicted = coefficients[0] + crossing_t*coefficients[1] + .5*gravity*crossing_t**2
        expected = position + velocity*crossing_t + .5*gravity*crossing_t**2
        planned_cart = np.array([.4, .2, .105])
        np.testing.assert_allclose(to_base(predicted, planned_cart, rotation),
                                   to_base(expected, planned_cart, rotation), atol=1e-12)

    def test_translation_and_yaw_round_trip(self):
        theta = .7
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1.]])
        point = np.array([.2, -.4, 1.3])
        np.testing.assert_allclose(to_base(to_world(point, [.3, .1, .2], rotation), [.3, .1, .2], rotation), point)

    def test_mobile_planner_accounts_for_future_cart_translation(self):
        planner = object.__new__(MobileCatchMPC)
        planner.base = SimpleNamespace(goal=np.array([.4, -.2]), qadr=[0, 1])
        state = SimpleNamespace(qpos=np.array([.1, -.1]))
        plan = SimpleNamespace(point=np.array([.5, .2, .8]))
        with patch.object(WideCatchMPC, 'solve', return_value=(plan, {'wall_s': 0.})) as solve:
            result, _ = planner.solve(state, np.array([.9, .2, 1.]), np.zeros(3), 0., None)
        np.testing.assert_allclose(solve.call_args.args[1], [.6, .3, 1.])
        np.testing.assert_allclose(result.forecast_point, [.8, .1, .8])


if __name__ == '__main__':
    unittest.main()
