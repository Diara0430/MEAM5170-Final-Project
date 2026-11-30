"""Analyze matched contact-phase feedback, including shadow and repeat controls."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


POLICIES=('original','original_repeat','shadow','active')


def save(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
    with a.input.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    groups=defaultdict(dict)
    for row in rows:
        key=(row['seed'],row['scenario'],row['profile']);policy=row['policy']
        if policy in groups[key]:raise ValueError(f'Duplicate {key} {policy}')
        groups[key][policy]=row
    captures=[];pairs=[];summary=[]
    for key,g in groups.items():
        base=g['captured'];eligible=base['accepted']=='1' and bool(base['first_contact_s'])
        captures.append(dict(seed=key[0],case=key[1],profile=key[2],accepted=base['accepted'],
                             first_contact_s=base['first_contact_s'],eligible=int(eligible),held=base['held']))
        if not eligible:
            if any(v in g for v in POLICIES):raise ValueError(f'Unexpected replay {key}')
            continue
        if any(v not in g for v in POLICIES):raise ValueError(f'Missing replay {key}')
        original=g['original']
        for v in POLICIES:
            r=g[v]
            if not r['first_state_max_abs_diff'] or float(r['first_state_max_abs_diff'])>1e-9:
                raise ValueError(f'First-contact mismatch {key}/{v}')
            pairs.append(dict(seed=key[0],case=key[1],profile=key[2],policy=v,held=int(r['held']),
                qualified=int(r['qualified']),floor=int(bool(r['floor_s'])),
                gain=int(original['held']=='0' and r['held']=='1'),loss=int(original['held']=='1' and r['held']=='0'),
                changed_steps=int(r['phase_modified_steps']),gated_steps=int(r['phase_gated_steps']),
                middle_delay_ms=float(r['middle_max_delay_ms']),ring_delay_ms=float(r['ring_max_delay_ms']),
                peak_rebound_delta=float(r['rebound_80_200_m_s'])-float(original['rebound_80_200_m_s']),
                peak_proximal_speed_delta=float(r['proximal_peak_speed_rad_s'])-float(original['proximal_peak_speed_rad_s']),
                peak_normal_delta=float(r['peak_normal_first100ms_N'])-float(original['peak_normal_first100ms_N']),
                deadline_misses=int(r['deadline_misses']),first_state_difference=float(r['first_state_max_abs_diff'])))
    for v in POLICIES:
        group=[r for r in pairs if r['policy']==v]
        if not group:continue
        summary.append(dict(policy=v,eligible_captures=len(group),held=sum(r['held'] for r in group),
            qualified=sum(r['qualified'] for r in group),floor=sum(r['floor'] for r in group),
            gains=sum(r['gain'] for r in group),losses=sum(r['loss'] for r in group),
            runs_gated=sum(r['gated_steps']>0 for r in group),runs_modified=sum(r['changed_steps']>0 for r in group),
            max_delay_ms=max(max(r['middle_delay_ms'],r['ring_delay_ms']) for r in group),
            median_rebound_delta_m_s=float(np.median([r['peak_rebound_delta'] for r in group])),
            median_proximal_speed_delta_rad_s=float(np.median([r['peak_proximal_speed_delta'] for r in group])),
            median_normal_delta_N=float(np.median([r['peak_normal_delta'] for r in group])),
            deadline_misses=sum(r['deadline_misses'] for r in group)))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    save(a.output_dir/'captures.csv',captures);save(a.output_dir/'pairs.csv',pairs);save(a.output_dir/'summary.csv',summary)
    if summary:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
        labels=['Original','Repeat','Shadow','Active']
        axes[0].bar(labels,[r['held'] for r in summary],color='#528eaa')
        axes[0].set_ylabel('Held cases');axes[0].set_title(f"Matched holds (n={summary[0]['eligible_captures']})")
        axes[1].bar(labels,[r['median_rebound_delta_m_s'] for r in summary],color='#d99350')
        axes[1].set_ylabel('Median change (m/s)');axes[1].set_title('Outward-speed proxy vs. original')
        for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        fig.savefig(a.output_dir/'summary.png',dpi=160);plt.close(fig)
    print('captures',len(captures),'eligible',sum(r['eligible'] for r in captures))
    for row in summary:print(row)


if __name__=='__main__':main()
