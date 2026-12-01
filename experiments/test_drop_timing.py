"""Failure-timing helpers (numpy only)."""
import unittest

import numpy as np

from experiments.drop_timing import escape_events, failure_events, retained_at_end


class DropTimingTest(unittest.TestCase):
    def test_first_broken_clause(self):
        frames = [(0., True, False, 0.), (300., True, False, 0.), (402., False, False, 3.),
                  (500., True, False, 26.), (600., True, True, 40.)]
        out = failure_events(frames)
        self.assertEqual((out["first_gap_ms"], out["drift_exceed_ms"], out["floor_ms"]), (402., 500., 600.))
        self.assertEqual(out["first_failure_ms"], 402.)

    def test_gap_before_hold_window_is_ignored(self):
        out = failure_events([(100., False, False, 0.), (300., True, False, 0.)])
        self.assertIsNone(out["first_failure_ms"])

    def test_loss_and_retention(self):
        lost = [(float(i), np.array([0., -.06, -.05]) + [0, -.001*i, 0], i < 50) for i in range(100)]
        out = escape_events(lost)
        self.assertEqual(out["loss_ms"], 49.)
        self.assertAlmostEqual(out["loss_height_mm"], 50.)
        self.assertEqual(retained_at_end(lost, None)["retained_end"], 0)       # no contact at the end
        kept = [(float(i), np.array([0., -.06, -.05]), True) for i in range(100)]
        self.assertIsNone(escape_events(kept)["loss_ms"])
        self.assertEqual(retained_at_end(kept, None)["retained_end"], 1)
        self.assertEqual(retained_at_end(kept, 80.)["retained_end"], 0)        # touched the floor


if __name__ == "__main__":
    unittest.main()
