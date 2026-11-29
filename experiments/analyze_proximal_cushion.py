"""Summarize proximal/cushion trials, retaining non-applied and unmatched runs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.proximal_cushion_study import VARIANTS,save


def number(x):
    return None if x in ('',None) else float(x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    with a.input.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    indexed={}
    for r in rows:
        key=(int(r['seed']),int(r['scenario']),r['profile'],r['variant'])
        if key in indexed:raise ValueError(f'Duplicate {key}')
        indexed[key]=r
    groups=defaultdict(list)
    for r in rows:groups[(r['profile'],r['variant'])].append(r)
    summary=[]
    for (profile,variant),group in sorted(groups.items()):
        applied=[r for r in group if int(r['accepted'])]
        def med(key):
            values=[number(r[key]) for r in applied if number(r[key]) is not None]
            return None if not values else float(np.median(values))
        summary.append(dict(profile=profile,variant=variant,trials=len(group),accepted=len(applied),
            held=sum(int(r['held']) for r in group),qualified=sum(int(r['qualified']) for r in group),
            applied_peak_force_median_N=med('peak_normal_first100ms_N'),
            applied_rebound_80_200_median_m_s=med('rebound_80_200_m_s'),
            applied_retreat_200_median_mm=med('palm_retreat_200_mm'),
            buffer_steps=sum(int(r['buffer_steps']) for r in group),
            buffer_over_2ms=sum(int(r['buffer_over_2ms']) for r in group),
            buffer_qp_failed=sum(int(r['buffer_qp_failed']) for r in group)))
    pairs=[]
    for (seed,case,profile,variant),r in indexed.items():
        if variant=='original':continue
        base=indexed.get((seed,case,profile,'original'))
        if base is None:continue
        t1,t2=number(base['first_contact_s']),number(r['first_contact_s'])
        v1,v2=number(base['first_normal_relative_speed_m_s']),number(r['first_normal_relative_speed_m_s'])
        same=bool(int(base['accepted']) and int(r['accepted']) and t1 is not None and t2 is not None and
                  abs(t1-t2)<1e-9 and base['plans_applied']==r['plans_applied'] and
                  v1 is not None and v2 is not None and abs(v1-v2)<.01)
        b,n=number(base['rebound_80_200_m_s']),number(r['rebound_80_200_m_s'])
        force1,force2=number(base['peak_normal_first100ms_N']),number(r['peak_normal_first100ms_N'])
        pairs.append(dict(seed=seed,case=case,profile=profile,variant=variant,
            baseline_accepted=base['accepted'],variant_accepted=r['accepted'],precontact_screen=int(same),
            baseline_first_contact_s=t1,variant_first_contact_s=t2,
            baseline_plans=base['plans_applied'],variant_plans=r['plans_applied'],
            baseline_held=base['held'],variant_held=r['held'],
            rebound_change_m_s=None if b is None or n is None else n-b,
            peak_force_change_N=None if force1 is None or force2 is None else force2-force1))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    save(a.output_dir/'summary.csv',summary);save(a.output_dir/'pairs.csv',pairs)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    labels=list(VARIANTS);x=np.arange(len(labels));profiles=sorted({r['profile'] for r in summary})
    for ax,metric,title in ((axes[0],'held','Held for 2 s'),(axes[1],'accepted','Accepted arm plan')):
        for j,profile in enumerate(profiles):
            vals=[next((r[metric] for r in summary if r['profile']==profile and r['variant']==v),0) for v in labels]
            ax.bar(x+(j-(len(profiles)-1)/2)*.35,vals,width=.35,label=profile.title())
        max_trials=max(r['trials'] for r in summary)
        ax.set_ylim(0,max_trials+.25);ax.set_yticks(range(max_trials+1))
        ax.set_xticks(x,[v.replace('_','\n') for v in labels]);ax.set_ylabel('Throws');ax.set_title(title);ax.legend();ax.grid(axis='y',alpha=.2)
    fig.suptitle('Exploratory cuboid trials; planner timing varies')
    fig.savefig(a.output_dir/'summary.png',dpi=160);plt.close(fig)
    for r in summary:print(r)
    print('Both applied and matched pre-contact screening:',sum(r['precontact_screen'] for r in pairs),'/',len(pairs))


if __name__=='__main__':main()
