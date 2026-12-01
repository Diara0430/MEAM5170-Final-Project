"""Wind-gated rolling track and best-effort planner fallback."""
import unittest
from unittest.mock import patch

import numpy as np

from controllers.catching_mpc import CatchingMPC
from controllers.wind_track import WindAwarePlanner, WindTrack, best_effort
from experiments.rolling_success import StudyTrack

G = np.array([0., 0., -9.81])


def flight(observer, acceleration, duration=.9, rate=50):
    p0, v0 = np.array([0., 0., 1.]), np.array([2., 0., 3.])
    for t in np.arange(1, int(duration*rate)+1) / rate:
        observer.sample(t, p0 + v0*t + .5*acceleration*t*t)
    return observer


def make(cls):
    return cls(G, np.random.SeedSequence([950, 0, 93]), profile="normal", seed=950, case=0, long_track=True)


class WindTrackTest(unittest.TestCase):
    def test_calm_flight_is_unchanged(self):
        plain, wind = flight(make(StudyTrack), G), flight(make(WindTrack), G)
        self.assertEqual(wind.wind_ticks, 0)
        np.testing.assert_allclose(wind.estimate.position, plain.estimate.position)
        np.testing.assert_allclose(wind.estimate.gravity, G)

    def test_constant_wind_is_estimated(self):
        a_w = np.array([3., 1., 0.])
        observer = flight(make(WindTrack), G + a_w)
        self.assertGreater(observer.wind_ticks, 0)
        self.assertTrue(observer.estimate.gust_detected)
        np.testing.assert_allclose(observer.estimate.gravity, G + a_w, atol=.8)

    def test_planner_uses_estimate(self):
        class Planner(WindAwarePlanner):
            pass
        planner = Planner()
        planner.observer = flight(make(WindTrack), G + np.array([3., 0., 0.]))
        np.testing.assert_allclose(planner.ball_acceleration, planner.observer.estimate.gravity)
        planner.observer = make(WindTrack)
        self.assertIsNone(planner.ball_acceleration)

    def test_best_effort_only_when_no_plan(self):
        from collections import Counter

        class Plan:
            fallback = False

        class Base:
            def __init__(self, result):
                self.result, self.rejections, self.anchor = result, Counter(), None

            def solve(self, data, p, v, now, previous, durations=None, **kwargs):
                return self.result, dict(feasible_candidates=0)

        calls = []

        def relaxed(planner, data, p, v, now, previous, durations, _relaxed):
            calls.append((planner.fallback_tolerance, tuple(durations), _relaxed))
            return Plan(), {}

        planner_type = type("P", (best_effort(None, .08), Base), {})
        with patch.object(CatchingMPC, "solve", relaxed):
            found = Plan()
            self.assertIs(planner_type(found).solve(None, 0, 0, 0, None, [.3, .1, .2, .4])[0], found)
            self.assertEqual(calls, [])
            planner = planner_type(None)
            plan, info = planner.solve(None, 0, 0, 0, None, [.3, .1, .2, .4])
            self.assertTrue(plan.fallback)
            self.assertEqual(calls, [(.08, (.2, .3, .4), True)])
            self.assertIsNone(planner.fallback_tolerance)
            self.assertEqual(planner.rejections["fallback_used"], 1)
            planner.anchor = object()                  # locked target: no fallback
            self.assertIsNone(planner.solve(None, 0, 0, 0, None, [.3])[0])
        with self.assertRaises(ValueError):
            best_effort(None, .004)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            WindTrack(G, 0, profile="normal", seed=0, case=0, long_track=True, window=10, short_window=16)


if __name__ == "__main__":
    unittest.main()
