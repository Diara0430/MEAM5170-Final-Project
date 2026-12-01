"""Pre-contact finger closure timing (needs MuJoCo)."""
import unittest

import mujoco

from controllers.hand import LeapHand
from controllers.lead_closure import DEFAULT_LEAD, LeadClosure
from controllers.sphere_cage import SphereCageClosure
from experiments.intercept_tracking import initial
from scene_setup.scene import build_scene


class LeadClosureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_scene("box")
        cls.data = initial(cls.model)
        cls.hand = LeapHand(cls.model)

    def test_invalid(self):
        for kwargs in (dict(lead=-.01), dict(lead=.5), dict(closure_duration=.01),
                       dict(arrival_jitter=-.01), dict(arrival_error=.2)):
            with self.assertRaises(ValueError):
                LeadClosure(self.model, self.hand, **kwargs)

    def test_closure_duration(self):
        self.assertEqual(LeadClosure(self.model, self.hand, closure_duration=.07).config.unloaded_duration, .07)

    def test_clock_starts_before_contact_and_is_not_restarted(self):
        calls = []
        parent_command, parent_prepare = SphereCageClosure.command, SphereCageClosure.prepare
        SphereCageClosure.command = lambda self, m, d, elapsed: calls.append(("command", round(elapsed, 6)))
        SphereCageClosure.prepare = lambda self, m, d, now, nominal: calls.append(("prepare", now))
        try:
            data = mujoco.MjData(self.model)
            mujoco.mj_copyData(data, self.model, self.data)
            f = LeadClosure(self.model, self.hand, lead=.04)
            f.prepare(self.model, data, .95, 1.0)      # before nominal - lead: preshape only
            f.prepare(self.model, data, .96, 1.0)      # closure clock starts
            f.prepare(self.model, data, .98, 1.0)
            data.time = 1.01                           # contact 10 ms late: run_case passes t - close = 0
            f.command(self.model, data, 0.)
        finally:
            SphereCageClosure.command, SphereCageClosure.prepare = parent_command, parent_prepare
        self.assertEqual(calls, [("prepare", .95), ("command", 0.), ("command", .02), ("command", .05)])
        self.assertEqual(f.diagnostics()["lead_steps"], 2)

    def test_default_lead_and_shape_catch_default(self):
        import inspect
        from experiments import shape_catch
        self.assertEqual(LeadClosure(self.model, self.hand).lead, DEFAULT_LEAD)
        self.assertEqual(DEFAULT_LEAD, .115)
        self.assertEqual(inspect.signature(shape_catch.simulate).parameters["grasp"].default, "early_close")

    def test_arrival_error_shifts_start(self):
        late = LeadClosure(self.model, self.hand, lead=.13, arrival_error=.015)
        self.assertAlmostEqual(late.arrival_offset, .015)
        data = mujoco.MjData(self.model)
        mujoco.mj_copyData(data, self.model, self.data)
        late.prepare(self.model, data, .88, 1.0)       # nominal - lead = .87, shifted start = .885
        self.assertIsNone(late.early)
        late.prepare(self.model, data, .886, 1.0)
        self.assertEqual(late.early, .886)

    def test_jitter_is_seeded(self):
        a = LeadClosure(self.model, self.hand, arrival_jitter=.015, jitter_seed=(1301, 4, 71))
        b = LeadClosure(self.model, self.hand, arrival_jitter=.015, jitter_seed=(1301, 4, 71))
        c = LeadClosure(self.model, self.hand, arrival_jitter=.015, jitter_seed=(1301, 5, 71))
        self.assertEqual(a.arrival_offset, b.arrival_offset)
        self.assertNotEqual(a.arrival_offset, c.arrival_offset)

    def test_zero_lead_is_nominal(self):
        f = LeadClosure(self.model, self.hand, lead=0.)
        self.assertIsNone(f.early)


if __name__ == "__main__":
    unittest.main()
