"""Analyze matched per-digit load traces on a common post-contact time grid."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.matched_contact_audit import NAMES
from experiments.proximal_cushion_study import save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    with (a.runs/'trials.csv').open(encoding='utf-8-sig',newline='') as f:trials=list(csv.DictReader(f))
    with (a.runs/'frames.csv').open(encoding='utf-8-sig',newline='') as f:frames=list(csv.DictReader(f))
    bytrial={}
    for r in trials:
        key=(int(r['seed']),int(r['scenario']),r['profile'],r['run_kind'],float(r['scale']))
        if key in bytrial:raise ValueError(f'Duplicate {key}')
        bytrial[key]=r
    byframe=defaultdict(dict)
    for r in frames:
        t=round(float(r['ms']),5)
        if abs(t/10-round(t/10))>1e-7:continue
        key=(int(r['seed']),int(r['case']),r['profile'],float(r['scale']))
        if t in byframe[key]:raise ValueError('Duplicate frame')
        byframe[key][t]=r
    captures=[r for r in trials if r['run_kind']=='captured'];pairs=[]
    for cap in captures:
        if not int(cap['accepted']) or cap['first_contact_s']=='':continue
        seed,case,profile=int(cap['seed']),int(cap['scenario']),cap['profile']
        keys=[(seed,case,profile,'replayed',s) for s in (1.,.75)]
        if any(k not in bytrial for k in keys):raise ValueError(f'Incomplete matched pair {seed}/{case}/{profile}')
        base,short=[bytrial[k] for k in keys]
        if any(float(r['first_state_max_abs_diff'])>1e-9 or not int(r['accepted']) for r in (base,short)):
            raise ValueError('Invalid contact match')
        b=byframe[(seed,case,profile,1.)];s=byframe[(seed,case,profile,.75)]
        times=sorted(t for t in b.keys()&s.keys() if 300.-1e-6<=t<=800.+1e-6)
        item=dict(seed=seed,case=case,profile=profile,baseline_held=int(base['held']),shorter_held=int(short['held']),
                  classification='lost_hold' if int(base['held']) and not int(short['held']) else
                                 'both_held' if int(base['held']) and int(short['held']) else 'other',
                  baseline_first_gap_ms=base['first_gap_300_800_ms'],shorter_first_gap_ms=short['first_gap_300_800_ms'],
                  common_10ms_frames=len(times),common_last_ms=None if not times else max(times),
                  full_300_800=int(len(times)==51 and times[0]==300. and times[-1]==800.))
        for name in NAMES:
            for label,trace in (('baseline',b),('shorter',s)):
                item[label+'_'+name+'_loaded_fraction']=None if not times else float(np.mean([float(trace[t][name+'_normal_N'])>=.02 for t in times]))
                item[label+'_'+name+'_mean_N']=None if not times else float(np.mean([float(trace[t][name+'_normal_N']) for t in times]))
        for label,trace in (('baseline',b),('shorter',s)):
            item[label+'_stable_opposition_fraction']=None if not times else float(np.mean([int(trace[t]['stable_opposed']) for t in times]))
        pairs.append(item)
    summary=[]
    for profile in sorted({r['profile'] for r in captures}):
        g=[r for r in pairs if r['profile']==profile];full=[r for r in g if r['full_300_800']]
        item=dict(profile=profile,captures=sum(r['profile']==profile for r in captures),
                  applied_captures=sum(int(r['accepted']) for r in captures if r['profile']==profile),
                  pairs=len(g),lost_hold=sum(r['classification']=='lost_hold' for r in g),
                  both_held=sum(r['classification']=='both_held' for r in g),full_300_800_pairs=len(full))
        for name in NAMES:
            changes=[r['shorter_'+name+'_loaded_fraction']-r['baseline_'+name+'_loaded_fraction'] for r in full]
            item['median_change_'+name+'_loaded_fraction']=None if not changes else float(np.median(changes))
        changes=[r['shorter_stable_opposition_fraction']-r['baseline_stable_opposition_fraction'] for r in full]
        item['median_change_stable_opposition_fraction']=None if not changes else float(np.median(changes))
        summary.append(item)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    save(a.output_dir/'pairs.csv',pairs);save(a.output_dir/'summary.csv',summary)
    lost=[r for r in pairs if r['classification']=='lost_hold']
    if lost:
        import matplotlib.pyplot as plt
        ex=lost[0];key=(ex['seed'],ex['case'],ex['profile'])
        fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,constrained_layout=True)
        for ax,scale,title in zip(axes,(1.,.75),('Original proximal targets','75% proximal targets')):
            trace=byframe[(*key,scale)];ts=sorted(t for t in trace if t<=800.)
            for name in NAMES:ax.plot(ts,[float(trace[t][name+'_normal_N']) for t in ts],label=name.title())
            ax.set_yscale('symlog',linthresh=.1);ax.axvline(300,color='gray',linestyle='--',linewidth=1)
            ax.set_ylabel('Normal load (N)');ax.set_title(title);ax.grid(alpha=.2)
        axes[0].legend(ncol=5,fontsize=8);axes[1].set_xlabel('Time after first contact (ms)')
        fig.suptitle(f"Matched contact trace: seed {key[0]}, case {key[1]}, {key[2]} observations")
        fig.savefig(a.output_dir/'contact_example.png',dpi=160);plt.close(fig)
        print('Illustrative lost-hold case:',key,flush=True)
    for r in summary:print(r,flush=True)


if __name__=='__main__':main()
