"""Tests for contact-window scoring and boundary-spanning missing contact."""
import unittest
from experiments.contact_gap_scoring import contact_gaps, summarize, describe_gap


def frame(t,contact,floor=0,drift=0):
    return dict(ms=str(t),raw_finger_contact=str(contact),floor=str(floor),drift_mm=str(drift),palm_normal_N='1')


def motion(t):
    return dict(ms=str(t),hold_rotation_deg='0' if t>=300 else '',obj_palm_x_mm=str(t/2),
                obj_palm_y_mm='0',obj_palm_z_mm='0')


class GapScoringTests(unittest.TestCase):
    def test_gap_crossing_scoring_boundary(self):
        frames=[frame(t,0 if 256<=t<=300 else 1) for t in range(2,2302,2)]
        summary,gaps=summarize(frames,0)
        self.assertEqual(summary['longest_gap_ms'],2.)
        self.assertEqual(summary['held_gap_le_2ms'],1)
        detail=describe_gap(*gaps[0],[motion(t) for t in range(2,2302,2)],frames)
        self.assertEqual(detail['observed_full_start_ms'],256.)
        self.assertEqual(detail['observed_full_duration_ms'],46.)
        self.assertFalse(detail['full_start_censored'])
        self.assertAlmostEqual(detail['full_onset_to_last_plus20_displacement_mm'],32.)
        self.assertAlmostEqual(detail['score_onset_to_last_plus20_displacement_mm'],10.)

    def test_floor_remains_failure_under_tolerance(self):
        frames=[frame(t,0 if t==300 else 1,floor=int(t==400)) for t in range(2,2302,2)]
        summary,_=summarize(frames,0)
        self.assertEqual(summary['held_gap_le_50ms'],0)

    def test_missing_steps_rejected(self):
        with self.assertRaises(ValueError):contact_gaps([frame(300,0),frame(304,1)])


if __name__=='__main__':unittest.main()
