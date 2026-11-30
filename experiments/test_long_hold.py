"""Check post-contact scoring boundaries and incomplete observation reporting."""
import unittest
from experiments.analyze_long_hold import summarize


class LongHoldTests(unittest.TestCase):
    def test_scoring_boundaries_and_incomplete_trace(self):
        def f(t,floor,contact,drift):
            return dict(ms=str(t),floor=str(floor),raw_finger_contact=str(contact),drift_mm=str(drift))
        result=summarize([f(298,0,0,26),f(300,0,1,25),f(302,0,0,25.1),f(500,1,0,26)])
        self.assertEqual(result['finger_gap_after_300_ms'],302.)
        self.assertEqual(result['first_drift_over25_ms'],302.)
        self.assertEqual(result['floor_first_ms'],500.)
        self.assertEqual(result['scoring_window_complete'],0)
        self.assertEqual(result['max_hold_drift_mm'],26.)

    def test_missing_trace_rejected(self):
        with self.assertRaises(ValueError):summarize([])


if __name__=='__main__':unittest.main()
