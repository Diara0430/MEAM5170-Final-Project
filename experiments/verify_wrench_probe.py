"""Independently reconstruct each saved contact LP from the serialized CSVs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.static_wrench_diagnostic import gravity_wrench


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def key(r):return (r['seed'],r['case'],r['profile'],r['capture'],r['policy'],r['ms'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,required=True);a=p.parse_args()
    states=read(a.input_dir/'states.csv');wrenches=read(a.input_dir/'wrench.csv')
    state={key(r):r for r in states}
    if len(state)!=len(states):raise ValueError('Duplicate state')
    contacts=defaultdict(list);path=a.input_dir/'contacts.csv'
    for r in read(path) if path.exists() else []:
        basis=np.array([[float(r['nx']),float(r['t1x']),float(r['t2x'])],
                        [float(r['ny']),float(r['t1y']),float(r['t2y'])],
                        [float(r['nz']),float(r['t1z']),float(r['t2z'])]])
        contacts[key(r)].append(dict(offset=np.array([float(r['rx']),float(r['ry']),float(r['rz'])]),
                                    basis=basis,mu=np.array([float(r['mu1']),float(r['mu2'])])))
    checked=0
    for r in wrenches:
        k=key(r);s=state[k];cs=contacts[k]
        if len(cs)!=int(s['contact_count']) or len(cs)!=int(r['contact_count']):raise AssertionError(f'Contact count {k}')
        gravity=np.array([float(s['gravity_x']),float(s['gravity_y']),float(s['gravity_z'])])
        out=gravity_wrench(cs,float(s['mass_kg']),gravity,float(s['radius_m']),
                           float(r['normal_cap_N']),float(r['friction_scale']))
        if out['status']!=r['status']:raise AssertionError(f'Status mismatch {k}')
        for field in ('normalized_residual','force_residual_N','torque_residual_Nm','within_tolerance'):
            expected=None if r[field]=='' else float(r[field]);actual=out[field]
            if (expected is None)!=(actual is None) or (expected is not None and not np.isclose(expected,actual,rtol=0.,atol=1e-8)):
                raise AssertionError(f'{field} mismatch {k}: {expected} vs {actual}')
        checked+=1
    if checked!=4*len(states):raise AssertionError('Unexpected assumptions per state')
    print('Reconstructed',checked,'LP diagnostics across',len(states),'captured snapshots')


if __name__=='__main__':main()
