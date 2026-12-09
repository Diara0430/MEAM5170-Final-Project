import unittest

import numpy as np

from experiments.mobile_replan_base import ReplanBase, natural_stop, quintic, within_limits


class FakeEstimate:
    """Straight-line crossing model: the ball reaches ``point`` at ``crossing`` (any height)."""
    def __init__(self, crossing, point):
        self.crossing, self.point = crossing, np.asarray(point, float)
        self.velocity = np.array([0., 0., -3.])
        self.time, self.gravity = 0., np.array([0., 0., -9.81])

    def descending_crossing(self, height):
        return self.crossing

    def at(self, t):
        return self.point, self.velocity


def make_base():
    from experiments.mixed_mobile_observed_catch import prepare_sequence
    model, data, options, _ = prepare_sequence()
    base = ReplanBase(model, options['intercept_origin'])
    base.begin(data)
    base.mode = 'arc'                   # skip the native short-flight classifier
    return model, data, base


class QuinticTests(unittest.TestCase):
    def test_natural_stop_is_reachable_with_small_effort(self):
        state = (np.zeros(2), np.array([.8, 0.]), np.zeros(2))
        goal = natural_stop(state, .4)
        curve = quintic(0., .4, state, goal)
        self.assertTrue(within_limits(curve, 0., .4, 1.65, 6.2))
        np.testing.assert_allclose(curve.derivative()(.4), 0., atol=1e-9)


class ReplanBaseTests(unittest.TestCase):
    def setUp(self):
        self.model, self.data, self.base = make_base()
        self.home = self.data.qpos[self.base.qadr].copy()

    def first_plan(self, crossing=1.0, offset=(.20, .10)):
        base, data = self.base, self.data
        point = base.standby + np.r_[offset, 0.]
        estimate = FakeEstimate(crossing, point)
        data.time = 0.
        base.command(data, 0., estimate)
        base.command(data, .03, estimate)          # initial plan after the 20 ms delay
        self.assertIsNotNone(base.curve)
        return estimate, point

    def test_deadline_moving_earlier_moves_the_stop_earlier(self):
        _, point = self.first_plan(crossing=1.0)
        old_stop = self.base.curve.x[-1]
        earlier = FakeEstimate(.80, point)
        self.base.command(self.data, .15, earlier)
        new_stop = self.base.curve.x[-1]
        self.assertLess(new_stop, old_stop)
        self.assertAlmostEqual(new_stop, .80 - self.base.settle_lead, places=9)
        self.assertTrue(within_limits(self.base.curve, .15, new_stop, self.base.speed_limit, self.base.accel_limit))

    def test_infeasible_goal_is_shrunk_not_cancelled(self):
        _, point = self.first_plan(crossing=1.0, offset=(.05, 0.))
        far = FakeEstimate(.55, point + np.array([.9, .6, 0.]))
        self.base.command(self.data, .15, far)
        self.assertIsNotNone(self.base.curve)
        last = self.base.replans[-1]
        self.assertIn(last['outcome'], ('shrunk', 'kept'))
        if last['outcome'] == 'shrunk':
            self.assertLess(last['fraction'], 1.)
            self.assertTrue(within_limits(self.base.curve, .15, self.base.curve.x[-1],
                                          self.base.speed_limit, self.base.accel_limit))

    def test_no_replan_inside_commit_window_or_on_stale_estimate(self):
        estimate, point = self.first_plan(crossing=1.0)
        curve = self.base.curve
        self.base.command(self.data, .15, estimate)          # same estimate object: not fresh
        self.assertIs(self.base.curve, curve)
        late = FakeEstimate(.15 + self.base.commit_s - .01, point)
        self.base.command(self.data, .15, late)
        self.assertIs(self.base.curve, curve)

    def test_command_stays_continuous_at_replan(self):
        _, point = self.first_plan(crossing=1.0)
        before = self.base.curve(.15), self.base.velocity(.15)
        self.base.command(self.data, .15, FakeEstimate(.85, point + np.array([.05, 0., 0.])))
        after = self.base.curve(.15), self.base.velocity(.15)
        np.testing.assert_allclose(after[0], before[0], atol=1e-12)
        np.testing.assert_allclose(after[1], before[1], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
