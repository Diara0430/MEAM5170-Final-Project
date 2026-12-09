import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from experiments.mobile_base_integration import RequestBase, WindMobileMPC
from experiments.mobile_plan_gated_preshape import PlanGatedMPC
from controllers.catching_mpc import CatchingMPC
from controllers.blind_hand import blind
from controllers import timing
from experiments.tactile_sphere_center import TactileSphereMixin
from meam517_catching import config, parser_for


class TestIntegrationConfiguration(unittest.TestCase):
    def test_new_features_default_off(self):
        with patch.dict('os.environ', {}, clear=True):
            args = parser_for(config()).parse_args(['mobile'])
        self.assertFalse(args.wind_estimate)
        self.assertFalse(args.predictive_contact)
        self.assertFalse(args.base_request)
        self.assertFalse(args.base_locked)
        self.assertFalse(args.integration_audit)
        self.assertEqual(args.wind_profile, 'calm')
        self.assertEqual(args.timing, 'measured')

    def test_fixed_timing_environment_is_respected(self):
        with patch.dict('os.environ', {'MEAM_TIMING': 'fixed'}):
            self.assertEqual(parser_for(config()).parse_args(['mobile']).timing, 'fixed')

    def test_base_moves_only_beyond_radius(self):
        base = object.__new__(RequestBase)
        base.standby = np.array([.5, .1, .8])
        base._cart_now = np.array([.2, -.1])
        np.testing.assert_allclose(base.goal_for_contact([.8, 0., .8], .8), [.2, -.1])
        np.testing.assert_allclose(base.goal_for_contact([1., 0., .8], .8), [.35, -.1])
        self.assertEqual(base.choose_height(None, 0., None), .8)

    def test_request_rejects_late_existing_motion_plan(self):
        base = object.__new__(RequestBase)
        base.standby = np.array([.5, .1, .8])
        base.settle_lead = .15
        base.curve = SimpleNamespace(x=[0., .95])
        estimate = SimpleNamespace(descending_crossing=lambda height: 1.0)
        with patch('experiments.mobile_observed_catch.ObservedBase.update') as update:
            base.update(None, .5, estimate, False)
            update.assert_not_called()

    def test_flags_parse_independently(self):
        parser = parser_for(config())
        for flag, key in [('--wind-estimate', 'wind_estimate'),
                          ('--predictive-contact', 'predictive_contact'),
                          ('--base-request', 'base_request'), ('--base-locked', 'base_locked'),
                          ('--integration-audit', 'integration_audit')]:
            with self.subTest(flag=flag):
                args = parser.parse_args(['mobile', flag])
                self.assertTrue(getattr(args, key))

    def test_blind_hand_does_not_read_contact_observer(self):
        class Hand:
            def observe(self, model, data, velocity=None):
                raise AssertionError('contact force observer must not run')
        hand = blind(Hand)()
        hand.observe(None, None)
        self.assertEqual(hand.blind_calls, 1)

    def test_fallback_uses_shifted_base_and_bounded_relaxed_solve(self):
        planner = object.__new__(WindMobileMPC)
        planner.base = SimpleNamespace(goal=np.array([.3, .1]), qadr=[0, 1])
        planner.orientation, planner.approach = object(), object()
        state = SimpleNamespace(qpos=np.array([.1, 0.]))
        expected = SimpleNamespace(point=np.array([.5, .2, .8]))
        with patch.object(PlanGatedMPC, 'solve', return_value=(None, {'feasible_candidates': 0, 'wall_s': 0.})), \
             patch.object(CatchingMPC, 'solve', return_value=(expected, {'feasible_candidates': 1})) as solve:
            result, info = planner.solve(state, np.array([.7, .4, 1.]), np.zeros(3), 0., None, [.2, .3])
        self.assertIs(result, expected)
        np.testing.assert_allclose(solve.call_args.args[2], [.5, .3, 1.])
        self.assertTrue(solve.call_args.kwargs['_relaxed'])
        np.testing.assert_allclose(result.forecast_point, [.7, .3, .8])
        self.assertEqual(info['fallback'], 1)

    def test_front_fallback_uses_front_orientation_without_a_cart_goal(self):
        planner = object.__new__(WindMobileMPC)
        planner.base = SimpleNamespace(goal=None, mode='front', qadr=[0, 1])
        old_orientation, front_orientation = object(), object()
        planner.orientation, planner.front_orientation = old_orientation, front_orientation
        planner.approach, planner.front_approach = object(), object()
        state=SimpleNamespace(qpos=np.zeros(2))
        candidate=SimpleNamespace(point=np.array([.5,.2,.8]))
        def check_orientation(obj, *args, **kwargs):
            self.assertIs(obj.orientation, front_orientation)
            self.assertTrue(kwargs['_relaxed'])
            return candidate, {'feasible_candidates': 1}
        with patch.object(PlanGatedMPC, 'solve', return_value=(None, {'feasible_candidates':0,'wall_s':0.})), \
             patch.object(CatchingMPC, 'solve', side_effect=check_orientation):
            plan,_=planner.solve(state, np.array([.5,.2,1.]), np.zeros(3), 0., None, [.3])
        self.assertIs(plan,candidate)
        self.assertIs(planner.orientation,old_orientation)

    def test_fixed_timing_does_not_drop_slow_tactile_plan(self):
        class Base:
            def plan(self, model, data):
                return np.array([1.]), {'plan_overrun': 0}
        class Hand(TactileSphereMixin, Base):
            pass
        hand=object.__new__(Hand)
        hand._ik_requests=hand._ik_no_estimate=hand._ik_timed_out=0
        hand.support=SimpleNamespace(estimate=SimpleNamespace(fresh_at=lambda now: True,
            center_m=np.zeros(3), available_s=0.))
        hand._sphere_qadr=0
        hand._sphere_proxy=SimpleNamespace(qpos=np.zeros(7),qvel=np.zeros(6),time=0.)
        hand.cage_config=SimpleNamespace(period_s=.02)
        data=SimpleNamespace(time=0.,qpos=np.zeros(7))
        old_mode=timing.mode()
        try:
            timing.set_mode('fixed')
            with patch('experiments.tactile_sphere_center.perf_counter', side_effect=[0., 1.]):
                goal, info = hand.plan(None,data)
            self.assertIsNotNone(goal)
            self.assertEqual(info['plan_overrun'],0)
            self.assertEqual(info['plan_ms'],1000.)
        finally:
            timing.set_mode(old_mode)


if __name__ == '__main__':
    unittest.main()
