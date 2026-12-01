"""Late-replanning diagnostic of run_case (numpy only)."""
import unittest

import numpy as np

from experiments.mpc_ball_catch import late_replanning


class LateReplanningTest(unittest.TestCase):
    def test_counts_and_shifts_in_last_window(self):
        switches = [(.30, np.array([0., 0., 0.]), 1.00, None),
                    (.70, np.array([.01, 0., 0.]), 1.01, 1.5),
                    (.90, np.array([.01, .02, 0.]), 1.03, 3.0),
                    (.96, np.array([.01, .02, .01]), 1.02, 2.0),
                    (1.05, np.array([1., 1., 1.]), 2.0, 9.0)]      # after contact: ignored
        out = late_replanning(switches, 1.0)
        self.assertEqual(out["late_switches"], 2)                   # 0.90 and 0.96
        np.testing.assert_allclose(out["late_target_shift_mm"], 1000*np.linalg.norm([0., .02, .01]))
        self.assertAlmostEqual(out["late_time_shift_ms"], 10.)      # 1.02 vs 1.01
        self.assertEqual(out["late_max_accel_jump"], 3.0)
        self.assertAlmostEqual(out["last_switch_lead_ms"], 40.)

    def test_no_contact_or_no_plan(self):
        self.assertIsNone(late_replanning([], 1.0)["late_switches"])
        self.assertIsNone(late_replanning([(.2, np.zeros(3), 1., None)], None)["late_switches"])

    def test_all_switches_inside_window(self):
        out = late_replanning([(.9, np.zeros(3), 1., None), (.95, np.array([.003, 0, 0]), 1., .5)], 1.0)
        self.assertEqual(out["late_switches"], 2)
        self.assertAlmostEqual(out["late_target_shift_mm"], 3.)


if __name__ == "__main__":
    unittest.main()
