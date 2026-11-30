import unittest
from experiments.analyze_phase_lag import analyze


class LagAnalysisTest(unittest.TestCase):
    def test_known_phase_and_completion(self):
        joints, digits, original = [], [], []
        for ms in range(0, 302, 2):
            phase = .8 * ms / 1000
            row = {'ms': str(ms), 'middle_phase_s': str(phase), 'ring_phase_s': str(phase),
                   'middle_q_rad': '.3', 'ring_q_rad': '.4',
                   'middle_target_rad': '.5', 'ring_target_rad': '.6'}
            joints.append(row)
            original.append(dict(row, middle_q_rad='.2', ring_q_rad='.3'))
            digits.append({'ms': str(ms), 'loaded_mask': '2', 'stable_opposed': '0'})
        result = analyze(joints, digits, original)
        self.assertAlmostEqual(result['middle_lag_100_ms'], 20.)
        self.assertEqual(result['middle_reference_phase_complete_100'], 0)
        self.assertEqual(result['middle_reference_phase_complete_180'], 1)
        self.assertAlmostEqual(result['middle_q_difference_100_rad'], .1)

    def test_missing_phase_start_rejected(self):
        with self.assertRaises(ValueError):
            analyze([{'middle_phase_s': '0'}], [], [])


if __name__ == '__main__':
    unittest.main()


