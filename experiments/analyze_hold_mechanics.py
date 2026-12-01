"""Summarize contact load, tangential motion and friction proxies in hold windows."""
import argparse
import csv
from pathlib import Path
import numpy as np

GROUPS=('index','middle','ring','thumb','palm')


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def describe(rows,group,start,end):
    chosen=[r for r in rows if start<=float(r['ms'])<end]
    loaded=[r for r in chosen if int(r[group+'_contacts'])>0]
    speeds=[float(r[group+'_tangent_weighted_m_s']) for r in loaded if r[group+'_tangent_weighted_m_s'] not in ('','None')]
    ratios=[float(r[group+'_friction_ratio_max']) for r in loaded if r[group+'_friction_ratio_max'] not in ('','None')]
    loads=[float(r[group+'_normal_N']) for r in loaded]
    percentile=lambda values,q:float(np.percentile(values,q)) if values else None
    return dict(sampled_steps=len(chosen),loaded_steps=len(loaded),
                mean_normal_N=float(np.mean(loads)) if loads else None,
                tangent_median_m_s=percentile(speeds,50),tangent_p95_m_s=percentile(speeds,95),
                friction_ratio_p95=percentile(ratios,95),friction_ratio_valid_steps=len(ratios))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True);windows=[];trials=[]
    for root in a.inputs:
        for r in read(root/'trials.csv'):
            folder=root/('case_'+r['case']);policy=r['policy']
            path=folder/(policy+'_contact_dynamics.csv');motion=folder/(policy+'_motion.csv')
            if not path.exists() or not motion.exists():raise FileNotFoundError(path)
            contacts=read(path);states=read(motion)
            angles=[float(x['hold_rotation_deg']) for x in states if x['hold_rotation_deg'] not in ('','None')]
            trial={k:r[k] for k in ('seed','case','profile','shape','policy','held','qualified','drift_mm','first_state_max_abs_diff')}
            trial.update(last_motion_ms=float(states[-1]['ms']) if states else None,
                         max_hold_rotation_deg=max(angles) if angles else None,
                         floor_s=r['floor_s'],finger_gap_after_settle_s=r['finger_gap_after_settle_s'])
            trials.append(trial)
            for lo,hi in ((0,300),(300,800),(800,2300)):
                for group in GROUPS:
                    windows.append(dict(seed=r['seed'],case=r['case'],profile=r['profile'],shape=r['shape'],
                                        policy=policy,held=r['held'],start_ms=lo,end_ms=hi,group=group,
                                        **describe(contacts,group,lo,hi)))
    for name,rows in (('trials_summary.csv',trials),('windows.csv',windows)):
        if not rows:raise ValueError('No observations')
        with (a.output_dir/name).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('trials',len(trials),'windows',len(windows))


if __name__=='__main__':main()
