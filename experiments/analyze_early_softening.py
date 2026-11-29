"""Analyze matched original, shadow, and active contact-softening replays."""
import argparse
import csv
from pathlib import Path
import numpy as np
from experiments.proximal_cushion_study import save


def number(value):return None if value in ('',None) else float(value)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    with (a.runs/'trials.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    indexed={}
    for row in rows:
        key=(int(row['seed']),int(row['scenario']),row['profile'],row['policy'])
        if key in indexed:raise ValueError('Duplicate trial')
        indexed[key]=row
    captures=[r for r in rows if r['policy']=='captured'];pairs=[]
    comparisons=(('shadow_vs_original','original','shadow'),('active_vs_shadow','shadow','active'))
    for cap in captures:
        if not int(cap['accepted']) or cap['first_contact_s']=='':continue
        seed,case,profile=int(cap['seed']),int(cap['scenario']),cap['profile']
        keys=[(seed,case,profile,p) for p in ('original','shadow','active')]
        if any(k not in indexed for k in keys):raise ValueError('Incomplete matched set')
        for name,left,right in comparisons:
            before=indexed[(seed,case,profile,left)];after=indexed[(seed,case,profile,right)]
            if any(not int(r['accepted']) or number(r['first_state_max_abs_diff']) is None or
                   number(r['first_state_max_abs_diff'])>1e-9 for r in (before,after)):
                raise ValueError('First-contact mismatch')
            if int(indexed[(seed,case,profile,'shadow')]['softening_applied_steps'])!=0:
                raise ValueError('Shadow changed commands')
            item=dict(seed=seed,case=case,profile=profile,comparison=name,
                baseline_held=int(before['held']),variant_held=int(after['held']),
                baseline_qualified=int(before['qualified']),variant_qualified=int(after['qualified']),
                baseline_deadline_misses=int(before['deadline_misses']),variant_deadline_misses=int(after['deadline_misses']),
                variant_gated_steps=int(after['softening_gated_steps']),variant_applied_steps=int(after['softening_applied_steps']),
                first_state_max_abs_diff=number(after['first_state_max_abs_diff']))
            for metric in ('rebound_0_80_m_s','rebound_80_200_m_s','peak_normal_first100ms_N',
                           'proximal_peak_speed_rad_s','drift_mm','peak_accel',
                           'middle_peak_positive_joint_actuation_Nm','ring_peak_positive_joint_actuation_Nm'):
                b,v=number(before[metric]),number(after[metric]);item['baseline_'+metric]=b;item['variant_'+metric]=v
                item['delta_'+metric]=None if b is None or v is None else v-b
            pairs.append(item)
    summary=[]
    for profile in sorted({r['profile'] for r in captures}):
        for name,_,_ in comparisons:
            group=[r for r in pairs if r['profile']==profile and r['comparison']==name]
            item=dict(profile=profile,comparison=name,captures=sum(r['profile']==profile for r in captures),
                applied_captures=sum(int(r['accepted']) for r in captures if r['profile']==profile),pairs=len(group),
                baseline_held=sum(r['baseline_held'] for r in group),variant_held=sum(r['variant_held'] for r in group),
                hold_gains=sum(not r['baseline_held'] and r['variant_held'] for r in group),
                hold_losses=sum(r['baseline_held'] and not r['variant_held'] for r in group),
                baseline_qualified=sum(r['baseline_qualified'] for r in group),variant_qualified=sum(r['variant_qualified'] for r in group),
                variant_nonzero_action_cases=sum(r['variant_applied_steps']>0 for r in group))
            for metric in ('rebound_0_80_m_s','rebound_80_200_m_s','peak_normal_first100ms_N',
                           'proximal_peak_speed_rad_s','drift_mm','peak_accel',
                           'middle_peak_positive_joint_actuation_Nm','ring_peak_positive_joint_actuation_Nm'):
                values=[r['delta_'+metric] for r in group if r['delta_'+metric] is not None]
                item['median_delta_'+metric]=None if not values else float(np.median(values))
            summary.append(item)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    save(a.output_dir/'pairs.csv',pairs);save(a.output_dir/'summary.csv',summary)
    if pairs:
        import matplotlib.pyplot as plt
        profiles=sorted({r['profile'] for r in captures});fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        x=np.arange(len(profiles))
        for shift,policy,label in ((-.25,'original','Original'),(0.,'shadow','Shadow'),(.25,'active','Active')):
            values=[sum(int(r['held']) for r in rows if r['profile']==profile and r['policy']==policy) for profile in profiles]
            axes[0].bar(x+shift,values,width=.24,label=label)
        maxn=max(sum(r['profile']==p for r in captures) for p in profiles)
        axes[0].set_ylim(0,maxn+.25);axes[0].set_yticks(range(maxn+1));axes[0].set_xticks(x,[p.title() for p in profiles])
        axes[0].set_ylabel('Matched throws held');axes[0].set_title('Two-second retention');axes[0].legend(fontsize=8)
        for i,profile in enumerate(profiles):
            values=[r['delta_rebound_80_200_m_s'] for r in pairs if r['profile']==profile and r['comparison']=='active_vs_shadow' and r['delta_rebound_80_200_m_s'] is not None]
            if values:
                axes[1].scatter([i]*len(values),values,alpha=.7)
                axes[1].plot([i-.2,i+.2],[np.median(values)]*2,color='black',lw=2)
        axes[1].axhline(0,color='gray',lw=1);axes[1].set_xticks(x,[p.title() for p in profiles])
        axes[1].set_ylabel('Active minus shadow (m/s)');axes[1].set_title('Outward velocity, 80–200 ms')
        for ax in axes:ax.grid(axis='y',alpha=.2)
        fig.suptitle('Contact-triggered proximal softening: matched trials')
        fig.savefig(a.output_dir/'summary.png',dpi=160);plt.close(fig)
    for item in summary:print(item,flush=True)


if __name__=='__main__':main()
