"""Check impulse bookkeeping reconstructed from saved per-step vectors."""
import argparse
import csv
from pathlib import Path
import numpy as np


def vec(row,label):return np.array([float(row[label+'_'+a]) for a in 'xyz'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',required=True,type=Path);a=p.parse_args()
    with (a.input_dir/'impulses.csv').open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    for row in rows:
        dt=float(row['dt_s'])
        checks=[(vec(row,'delta_p')-dt*(vec(row,'contact_f')+vec(row,'gravity_force')+vec(row,'external_f')),vec(row,'residual_p')),
                (vec(row,'delta_h')-dt*(vec(row,'contact_tau')+vec(row,'external_tau')),vec(row,'residual_h'))]
        for x,y in checks:
            if not np.allclose(x,y,rtol=0.,atol=1e-12):raise AssertionError('Impulse bookkeeping mismatch')
        for label in ('delta_p','delta_h','residual_p','residual_h'):
            normkey={'delta_p':'delta_p_Ns','delta_h':'delta_h_Nms','residual_p':'linear_residual_Ns',
                     'residual_h':'angular_residual_Nms'}[label]
            if not np.isclose(np.linalg.norm(vec(row,label)),float(row[normkey]),rtol=0.,atol=1e-12):
                raise AssertionError(f'Incorrect norm {normkey}')
    print('Checked impulse bookkeeping for',len(rows),'recorded physical steps',flush=True)


if __name__=='__main__':main()
