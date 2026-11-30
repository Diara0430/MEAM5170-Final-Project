"""Summarize matched proximal closure replays; keep ineligible captures explicit."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


VARIANTS=('control','control_repeat','angle_85','duration_150','duration_200')


def save(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    with a.input.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    groups=defaultdict(dict)
    for row in rows:
        key=(row['seed'],row['scenario'],row['profile']);variant=row['variant']
        if variant in groups[key]:raise ValueError(f'Duplicate {key} {variant}')
        groups[key][variant]=row
    captures=[];pairs=[];summary=[]
    for key,g in groups.items():
        if 'captured' not in g:raise ValueError(f'Missing capture {key}')
        capture=g['captured'];eligible=capture['accepted']=='1' and bool(capture['first_contact_s'])
        captures.append(dict(seed=key[0],case=key[1],profile=key[2],eligible=int(eligible),
            accepted=capture['accepted'],first_contact_s=capture['first_contact_s'],held=capture['held']))
        if not eligible:
            if any(v in g for v in VARIANTS):raise ValueError(f'Unexpected replay {key}')
            continue
        if any(v not in g for v in VARIANTS):raise ValueError(f'Missing replay {key}')
        base=g['control']
        for v in VARIANTS:
            r=g[v]
            if not r['first_state_max_abs_diff'] or float(r['first_state_max_abs_diff'])>1e-9:
                raise ValueError(f'Invalid first-contact match {key} {v}')
            pairs.append(dict(seed=key[0],case=key[1],profile=key[2],variant=v,
                held=int(r['held']),qualified=int(r['qualified']),floor=int(bool(r['floor_s'])),
                gain=int(base['held']=='0' and r['held']=='1'),loss=int(base['held']=='1' and r['held']=='0'),
                first_state_difference=float(r['first_state_max_abs_diff']),
                proximal_speed_delta=float(r['proximal_peak_speed_rad_s'])-float(base['proximal_peak_speed_rad_s']),
                proximal_angle_delta=float(r['proximal_peak_rad'])-float(base['proximal_peak_rad']),
                rebound_delta=float(r['rebound_80_200_m_s'])-float(base['rebound_80_200_m_s']),
                peak_force_delta=float(r['peak_normal_first100ms_N'])-float(base['peak_normal_first100ms_N']),
                deadline_misses=int(r['deadline_misses'])))
    for v in VARIANTS:
        g=[x for x in pairs if x['variant']==v]
        if not g:continue
        summary.append(dict(variant=v,eligible_captures=len(g),held=sum(x['held'] for x in g),
            qualified=sum(x['qualified'] for x in g),floor=sum(x['floor'] for x in g),
            gains=sum(x['gain'] for x in g),losses=sum(x['loss'] for x in g),
            median_speed_delta_rad_s=float(np.median([x['proximal_speed_delta'] for x in g])),
            median_angle_delta_rad=float(np.median([x['proximal_angle_delta'] for x in g])),
            median_rebound_delta_m_s=float(np.median([x['rebound_delta'] for x in g])),
            median_peak_force_delta_N=float(np.median([x['peak_force_delta'] for x in g])),
            total_deadline_misses=sum(x['deadline_misses'] for x in g)))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    save(a.output_dir/'captures.csv',captures);save(a.output_dir/'pairs.csv',pairs);save(a.output_dir/'summary.csv',summary)
    if summary:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        labels=['Control','Control repeat','Angle 85%','Duration 150%','Duration 200%']
        axes[0].bar(labels,[r['held'] for r in summary],color='#4d86a4');axes[0].set_ylabel('Held cases')
        axes[0].set_title(f"Matched holds (n={summary[0]['eligible_captures']})")
        axes[1].bar(labels,[r['median_speed_delta_rad_s'] for r in summary],color='#e19b55')
        axes[1].set_ylabel('Median change (rad/s)');axes[1].set_title('Peak proximal speed vs. control')
        for ax in axes:ax.tick_params(axis='x',labelrotation=30);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        fig.savefig(a.output_dir/'summary.png',dpi=160);plt.close(fig)
    print('captures',len(captures),'eligible',sum(x['eligible'] for x in captures),'paired rows',len(pairs))
    for row in summary:print(row)


if __name__=='__main__':main()
