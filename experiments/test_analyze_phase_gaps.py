import unittest
from experiments.analyze_phase_gaps import expand_contact, runs

class GapAuditTests(unittest.TestCase):
    def sample(self):
        times=set(range(290,2301,10))|{580,584}
        return [dict(ms=str(t),raw_finger_contact=str(int(not 580<=t<584)),floor='0') for t in sorted(times)]

    def test_sparse_transition_reconstructs_four_ms_gap(self):
        series,complete=expand_contact(self.sample())
        self.assertTrue(complete)
        self.assertEqual(runs(series),[(580,4,584)])

    def test_missing_periodic_samples_are_rejected(self):
        rows=[r for r in self.sample() if int(r['ms']) not in (500,510)]
        with self.assertRaises(ValueError):expand_contact(rows)

    def test_bad_grid_and_duplicates_rejected(self):
        rows=self.sample()
        with self.assertRaises(ValueError):expand_contact(rows+[dict(ms='501',raw_finger_contact='1',floor='0')])
        with self.assertRaises(ValueError):expand_contact(rows+[rows[0]])

if __name__=='__main__':unittest.main()

