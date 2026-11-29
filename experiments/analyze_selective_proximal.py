"""Summarize matched selective-index versus uniform-shortening experiments."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.matched_contact_audit import NAMES
from experiments.proximal_cushion_study import save


def num(x):return None if x in ('',None) else float(x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    with (a.runs/'trials.csv').open(encoding='utf-8-sig',newline='') as f:trials=list(csv.DictReader(f))
    with (a.runs/'frames.csv').open(encoding='utf-8-sig',newline='') as f:frames=list(csv.DictReader(f))
    indexed={}
    for r in trials:
        key=(int(r['seed']),int(r['scenario']),r['profile'],r['policy'])
        if key in indexed:raise ValueError('Duplicate trial')
        indexed[key]=r
    seq=defaultdict(dict)
    for f in frames:
        t=round(float(f['ms']),5)
        if abs(t/10-round(t/10))>1e-7:continue
        key=(int(f['seed']),int(f['case']),f['profile'],f['policy'])
        if t in seq[key]:raise ValueError('Duplicate trace frame')
        seq[key][t]=f
    captures=[r for r in trials if r['policy']=='captured'];pairs=[]
    for cap in captures:
        if not int(cap['accepted']) or cap['first_contact_s']=='':continue
        seed,case,profile=int(cap['seed']),int(cap['scenario']),cap['profile']
        keys=[(seed,case,profile,p) for p in ('original','all_short','index_short')]
        if any(k not in indexed for k in keys):raise ValueError('Incomplete matched trial set')
        base=indexed[keys[0]]
        for policy in ('all_short','index_short'):
            variant=indexed[(seed,case,profile,policy)]
            if any(not int(r['accepted']) or num(r['first_state_max_abs_diff']) is None or
                   num(r['first_state_max_abs_diff'])>1e-9 for r in (base,variant)):
                raise ValueError('First-contact mismatch')
            bt=seq[(seed,case,profile,'original')];vt=seq[(seed,case,profile,policy)]
            times=sorted(t for t in bt.keys()&vt.keys() if 300.-1e-6<=t<=800.+1e-6)
            row=dict(seed=seed,case=case,profile=profile,policy=policy,
                baseline_held=int(base['held']),variant_held=int(variant['held']),
                baseline_qualified=int(base['qualified']),variant_qualified=int(variant['qualified']),
                baseline_finger_gap_ms=base['first_gap_300_800_ms'],variant_finger_gap_ms=variant['first_gap_300_800_ms'],
                common_samples=len(times),full_window=int(len(times)==51 and times[0]==300. and times[-1]==800.))
            for metric in ('rebound_80_200_m_s','peak_normal_first100ms_N','proximal_peak_rad','drift_mm','peak_accel'):
                b,v=num(base[metric]),num(variant[metric])
                row['baseline_'+metric]=b;row['variant_'+metric]=v;row['delta_'+metric]=None if b is None or v is None else v-b
            for i,name in enumerate(NAMES):
                b=[bool(int(bt[t]['loaded_mask'])&(1<<i)) for t in times]
                v=[bool(int(vt[t]['loaded_mask'])&(1<<i)) for t in times]
                row['baseline_'+name+'_loaded_fraction']=None if not times else float(np.mean(b))
                row['variant_'+name+'_loaded_fraction']=None if not times else float(np.mean(v))
            pairs.append(row)
    summary=[]
    for profile in sorted({r['profile'] for r in captures}):
        for policy in ('all_short','index_short'):
            g=[r for r in pairs if r['profile']==profile and r['policy']==policy]
            summary_row=dict(profile=profile,policy=policy,captures=sum(r['profile']==profile for r in captures),
                applied_captures=sum(int(r['accepted']) for r in captures if r['profile']==profile),pairs=len(g),
                baseline_held=sum(r['baseline_held'] for r in g),variant_held=sum(r['variant_held'] for r in g),
                hold_gains=sum(not r['baseline_held'] and r['variant_held'] for r in g),
                hold_losses=sum(r['baseline_held'] and not r['variant_held'] for r in g),
                full_window_pairs=sum(r['full_window'] for r in g))
            for metric in ('rebound_80_200_m_s','peak_normal_first100ms_N','proximal_peak_rad','drift_mm','peak_accel'):
                values=[r['delta_'+metric] for r in g if r['delta_'+metric] is not None]
                summary_row['median_delta_'+metric]=None if not values else float(np.median(values))
            summary.append(summary_row)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    save(a.output_dir/'pairs.csv',pairs);save(a.output_dir/'summary.csv',summary)
    if pairs:
        import matplotlib.pyplot as plt
        profiles=sorted({r['profile'] for r in summary});x=np.arange(len(profiles));fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
        for offset,policy,label in ((-.25,'original','Original'),(0.,'all_short','All 75%'),(.25,'index_short','Index 75%')):
            vals=[]
            for profile in profiles:
                r=next(r for r in summary if r['profile']==profile and r['policy']==('all_short' if policy=='original' else policy))
                vals.append(r['baseline_held'] if policy=='original' else r['variant_held'])
            axes[0].bar(x+offset,vals,width=.24,label=label)
        max_n=max(r['captures'] for r in summary);axes[0].set_ylim(0,max_n+.25);axes[0].set_yticks(range(max_n+1))
        axes[0].set_xticks(x,[p.title() for p in profiles]);axes[0].set_ylabel('Matched throws held');axes[0].legend(fontsize=8)
        axes[0].set_title('Two-second retention')
        labels=[f"{r['profile'].title()}\n{r['policy']} (n={r['pairs']})" for r in summary]
        for i,r in enumerate(summary):
            values=[p['delta_rebound_80_200_m_s'] for p in pairs if p['profile']==r['profile'] and p['policy']==r['policy'] and p['delta_rebound_80_200_m_s'] is not None]
            if values:
                axes[1].scatter([i]*len(values),values,alpha=.65)
                axes[1].plot([i-.2,i+.2],[np.median(values)]*2,color='black',lw=2)
        axes[1].axhline(0,color='gray',lw=1);axes[1].set_xticks(range(len(labels)),labels,fontsize=8)
        axes[1].set_ylabel('Change vs original (m/s)');axes[1].set_title('Outward velocity, 80–200 ms')
        for ax in axes:ax.grid(axis='y',alpha=.2)
        fig.suptitle('Matched selective proximal closure; exploratory sample')
        fig.savefig(a.output_dir/'summary.png',dpi=160);plt.close(fig)
    for row in summary:print(row,flush=True)


if __name__=='__main__':main()
