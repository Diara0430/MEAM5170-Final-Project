"""Check sampled peak values and times in the contact-loss analysis."""
import unittest
from experiments.analyze_phase_loss import peak


class PhaseLossAnalysisTests(unittest.TestCase):
    def test_peak_ignores_missing_values_and_later_samples(self):
        rows=[{'ms':'0','value':''},{'ms':'20','value':'-2.0'},
              {'ms':'40','value':'1.0'},{'ms':'60','value':'-4.0'}]
        self.assertEqual(peak(rows,'value',50.),(2.,20.))
        self.assertEqual(peak(rows,'value',60.),(4.,60.))

    def test_peak_reports_missing_contact_as_unknown(self):
        self.assertEqual(peak([{'ms':'0','value':''}], 'value', 300.),(None,None))


if __name__=='__main__':unittest.main()
