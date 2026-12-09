import csv
import tempfile
import unittest
from pathlib import Path

from experiments.analyze_hold_compliance import read_rows, summarize


class HoldAnalysisTest(unittest.TestCase):
    def test_incomplete_checkpoints_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'seed_1.csv'
            with path.open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=['shape','seed','scenario','config']);writer.writeheader()
                writer.writerow(dict(shape='box',seed=1,scenario=0,config='realizable'))
            with self.assertRaises(ValueError):
                read_rows(Path(directory),(1,),('box',),('realizable',))

    def test_paired_gain_loss_counts(self):
        rows={}
        for case in range(8):
            for config in ('realizable','candidate'):
                won = case==0 if config=='candidate' else case==1
                row=dict(held=int(won),qualified=int(won),floor_ms='',hold_load_median_N='1',hold_slip_median_mm_s='2')
                for digit in ('index','middle','ring','thumb','palm'):
                    row['hold_'+digit+'_normal_N']='1';row['hold_'+digit+'_friction_ratio']='0.5'
                rows[('box',1,case,config)]=row
        summary,pairs=summarize(rows,(('original',('box',)),),(1,),('realizable','candidate'))
        self.assertEqual(summary[1]['held'],1)
        self.assertEqual(pairs[0]['baseline_only'],1)
        self.assertEqual(pairs[0]['candidate_only'],1)
        self.assertEqual(pairs[0]['p_exact'],1.)


if __name__=='__main__':unittest.main()
