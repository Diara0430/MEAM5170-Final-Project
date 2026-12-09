import unittest
from experiments.analyze_full_hold_drift import GROUPS,weighted_speed,analyze

class FullHoldAnalysisTests(unittest.TestCase):
    def row(self):
        row={}
        for group in GROUPS:
            row[group+'_normal_N']='0';row[group+'_tangent_weighted_m_s']=''
        return row

    def test_force_weighted_contact_speed(self):
        row=self.row();row.update(middle_normal_N='2',middle_tangent_weighted_m_s='.01',ring_normal_N='1',ring_tangent_weighted_m_s='.04')
        self.assertAlmostEqual(weighted_speed(row),.02)

    def test_no_loaded_contact_is_missing_not_zero(self):
        self.assertIsNone(weighted_speed(self.row()))

    def test_incomplete_trace_rejected(self):
        with self.assertRaises(ValueError):analyze({},[],[],[])

if __name__=='__main__':unittest.main()
