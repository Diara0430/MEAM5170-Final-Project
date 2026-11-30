"""Summarize paired, offline gravity-wrench diagnostics at common sampled times."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def save(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    rows=read(a.input_dir/'wrench.csv');trials=read(a.input_dir/'trials.csv');mapping=defaultdict(dict)
    for r in rows:
        key=(r['capture'],r['ms'],r['normal_cap_N'],r['friction_scale']);policy=r['policy']
        if policy in mapping[key]:raise ValueError(f'Duplicate {key}/{policy}')
        mapping[key][policy]=r
    paired=[]
    for key,g in mapping.items():
        if 'original' not in g or 'active' not in g:continue  # only observed shared time points
        x=g['original'];y=g['active']
        if x['within_tolerance'] not in ('0','1') or y['within_tolerance'] not in ('0','1'):
            raise ValueError(f'Unknown solver status {key}')
        paired.append(dict(capture=key[0],ms=key[1],normal_cap_N=key[2],friction_scale=key[3],
            original_contacts=int(x['contact_count']),active_contacts=int(y['contact_count']),
            original_status=x['status'],active_status=y['status'],
            original_residual=float(x['normalized_residual']),active_residual=float(y['normalized_residual']),
            original_within=int(x['within_tolerance']),active_within=int(y['within_tolerance']),
            original_angular_speed=float(x['angular_speed_rad_s']),active_angular_speed=float(y['angular_speed_rad_s']),
            original_interval_accel=None if not x['interval_accel_m_s2'] else float(x['interval_accel_m_s2']),
            active_interval_accel=None if not y['interval_accel_m_s2'] else float(y['interval_accel_m_s2'])))
    summary=[]
    for cap in (12.,100.):
        for mu in (.5,1.):
            for lo,hi in ((100.,300.),(300.,500.)):
                g=[r for r in paired if float(r['normal_cap_N'])==cap and float(r['friction_scale'])==mu
                   and lo<=float(r['ms'])<hi]
                if not g:continue
                summary.append(dict(normal_cap_N=cap,friction_scale=mu,window_start_ms=lo,window_end_ms=hi,
                    paired_snapshots=len(g),captures=len({r['capture'] for r in g}),
                    original_no_loaded=sum(r['original_contacts']==0 for r in g),
                    active_no_loaded=sum(r['active_contacts']==0 for r in g),
                    original_within=sum(r['original_within'] for r in g),active_within=sum(r['active_within'] for r in g),
                    both_within=sum(r['original_within'] and r['active_within'] for r in g),
                    original_only_within=sum(r['original_within'] and not r['active_within'] for r in g),
                    active_only_within=sum(r['active_within'] and not r['original_within'] for r in g),
                    median_original_angular_rad_s=float(np.median([r['original_angular_speed'] for r in g])),
                    median_active_angular_rad_s=float(np.median([r['active_angular_speed'] for r in g])),
                    median_original_interval_accel_m_s2=float(np.median([r['original_interval_accel'] for r in g if r['original_interval_accel'] is not None])),
                    median_active_interval_accel_m_s2=float(np.median([r['active_interval_accel'] for r in g if r['active_interval_accel'] is not None]))))
    save(a.output_dir/'paired.csv',paired);save(a.output_dir/'summary.csv',summary)
    if paired:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
        capture=sorted({int(r['capture']) for r in paired})[0]
        g=sorted([r for r in paired if int(r['capture'])==capture and float(r['normal_cap_N'])==12.
                  and float(r['friction_scale'])==1.],key=lambda r:float(r['ms']))
        t=[float(r['ms']) for r in g]
        for prefix,color in [('original','#347da4'),('active','#dd8244')]:
            axes[0].plot(t,[r[prefix+'_residual'] for r in g],label=prefix.title(),color=color)
            axes[1].plot(t,[r[prefix+'_angular_speed'] for r in g],label=prefix.title(),color=color)
        axes[0].set_ylabel('Normalized gravity\nwrench residual');axes[0].set_title('Simplified offline geometry check')
        axes[1].set_ylabel('Object angular\nspeed (rad/s)');axes[1].set_xlabel('Time after first contact (ms)')
        for ax in axes:ax.grid(alpha=.2);ax.legend()
        fig.savefig(a.output_dir/'gravity_diagnostic.png',dpi=160);plt.close(fig)
    print('paired snapshots across all assumptions',len(paired),'trials',len(trials),flush=True)
    for r in summary:print(r,flush=True)


if __name__=='__main__':main()
