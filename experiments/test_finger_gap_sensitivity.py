import unittest
from experiments.finger_gap_sensitivity import gap_runs, analyze


def frames(no_contact=(), floor_at=None, end=2300):
    return [dict(ms=str(t),finger='0' if t in no_contact else '1',
                 floor='1' if t == floor_at else '0',drift_mm='3')
            for t in range(300,end+1,2)]


class GapSensitivityTests(unittest.TestCase):
    def test_separate_gaps_and_longest_duration(self):
        rows = frames((500,502,504,506,600))
        self.assertEqual(gap_runs(rows,'finger'),[(500.,4),(600.,1)])
        _, result = analyze(rows,'finger')
        self.assertEqual(result['longest_gap_ms'],8)
        self.assertEqual(result['held_gap_le_4ms'],0)
        self.assertEqual(result['held_gap_le_8ms'],1)

    def test_floor_is_not_excused_by_gap_tolerance(self):
        _, result = analyze(frames((500,),floor_at=600,end=600),'finger')
        self.assertEqual(result['held_gap_le_20ms'],0)

    def test_missing_data_and_incomplete_run(self):
        rows=frames(end=700)
        self.assertIsNone(analyze(rows,'finger')[1]['held_gap_le_0ms'])
        del rows[5]
        with self.assertRaises(ValueError): gap_runs(rows,'finger')


if __name__=='__main__':unittest.main()
