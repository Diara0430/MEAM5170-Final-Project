"""Verify floor events, hold-phase gaps and incomplete observations."""
import unittest
import numpy as np
from experiments.drop_monitor import DropMonitor


class DropMonitorTests(unittest.TestCase):
    def sample(self, monitor, t, first, floor=False, finger=True, drift=0., position=None):
        eye=np.eye(3);zero=np.zeros(3)
        monitor.record(t,first,floor,finger,drift,zero,eye,zero if position is None else position,eye)

    def test_post_contact_floor_and_consecutive_gap(self):
        m=DropMonitor(.002)
        self.sample(m,0.,0.)
        self.sample(m,.300,0.,finger=True)
        self.sample(m,.302,0.,finger=False,drift=10.)
        self.sample(m,.304,0.,finger=False,drift=26.,position=np.array([.026,0.,0.]))
        self.sample(m,.306,0.,floor=True,finger=True,drift=26.)
        s=m.summary()
        self.assertEqual(s['floor_after_contact'],1)
        self.assertEqual(s['first_floor_s'],.306)
        self.assertAlmostEqual(s['longest_finger_gap_ms'],4.)
        self.assertAlmostEqual(s['total_finger_gap_ms'],4.)
        self.assertEqual(s['first_drift_over_limit_s'],.304)
        self.assertAlmostEqual(s['max_drift_mm'],26.)
        self.assertEqual(s['observation_complete'],0)

    def test_floor_before_hand_contact_is_not_post_contact_drop(self):
        m=DropMonitor(.002);self.sample(m,.2,None,floor=True,finger=False)
        s=m.summary()
        self.assertEqual(s['floor_before_contact'],1)
        self.assertEqual(s['floor_after_contact'],0)
        self.assertIsNone(s['max_drift_mm'])
        self.assertIsNone(s['observed_after_contact_s'])

    def test_full_window_does_not_claim_infinite_retention(self):
        m=DropMonitor(.002);self.sample(m,.1,.1)
        self.sample(m,.4,.1);self.sample(m,2.4,.1)
        s=m.summary()
        self.assertEqual(s['observation_complete'],1)
        self.assertEqual(s['floor_after_contact'],0)
        self.assertAlmostEqual(s['observed_after_contact_s'],2.3)


if __name__=='__main__':unittest.main()
