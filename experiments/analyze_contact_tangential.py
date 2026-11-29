"""Compare force-weighted contact-point tangential speeds on matched samples."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.contact_tangential_audit import NAMES
from experiments.proximal_cushion_study import save


def number(x):return None if x in ('',None) else float(x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    with (a.runs/'trials.csv').open(encoding='utf-8-sig',newline='') as f:trials=list(csv.DictReader(f))
    with (a.runs/'frames.csv').open(encoding='utf-8-sig',newline='') as f:frames=list(csv.DictReader(f))
    bytrial={}
    for r in trials:
        key=(int(r['seed']),int(r['scenario']),r['policy'])
        if key in bytrial:raise ValueError('Duplicate trial')
        bytrial[key]=r
    traces=defaultdict(dict)
    for r in frames:
        t=round(float(r['ms']),5)
        if abs(t/10-round(t/10))>1e-7:continue
        key=(int(r['seed']),int(r['case']),r['policy'])
        if t in traces[key]:raise ValueError('Duplicate frame')
        traces[key][t]=r
    pairs=[];metrics=[]
    for (seed,case,policy),b in sorted(bytrial.items()):
        if policy!='shadow' or not int(b['contacted']):continue
        v=bytrial.get((seed,case,'active'))
        if v is None or number(v['first_state_max_abs_diff']) is None or number(v['first_state_max_abs_diff'])>1e-9:
            raise ValueError('Missing or unmatched active run')
        outcome='gain' if not int(b['held']) and int(v['held']) else 'loss' if int(b['held']) and not int(v['held']) else 'same'
        pair=dict(seed=seed,case=case,outcome=outcome,shadow_held=int(b['held']),active_held=int(v['held']))
        for label,row in (('shadow',b),('active',v)):
            for field in ('first_floor_ms','first_finger_gap_after_300_ms','first_drift_over25_ms','drift_mm'):
                pair[label+'_'+field]=number(row.get(field))
        pairs.append(pair)
        traces_by_policy={name:traces[(seed,case,name)] for name in ('shadow','active')}
        common=set(traces_by_policy['shadow'])&set(traces_by_policy['active'])
        for window,lo,hi in (('early',0,300),('settle',300,800),('later',800,2000)):
            times=sorted(t for t in common if lo<=t<hi)
            for group in NAMES:
                item=dict(seed=seed,case=case,outcome=outcome,window=window,group=group,common_samples=len(times))
                for name,trace in traces_by_policy.items():
                    valid=[trace[t] for t in times if number(trace[t][group+'_tangent_weighted_m_s']) is not None]
                    speeds=[number(r[group+'_tangent_weighted_m_s']) for r in valid]
                    item[name+'_loaded_samples']=len(valid)
                    item[name+'_loaded_fraction']=None if not times else len(valid)/len(times)
                    item[name+'_median_tangent_mm_s']=None if not speeds else 1000*float(np.median(speeds))
                    item[name+'_p90_tangent_mm_s']=None if not speeds else 1000*float(np.percentile(speeds,90))
                    item[name+'_median_normal_N']=None if not valid else float(np.median([float(r[group+'_normal_N']) for r in valid]))
                both=[t for t in times if number(traces_by_policy['shadow'][t][group+'_tangent_weighted_m_s']) is not None and
                      number(traces_by_policy['active'][t][group+'_tangent_weighted_m_s']) is not None]
                item['both_loaded_samples']=len(both)
                changes=[1000*(float(traces_by_policy['active'][t][group+'_tangent_weighted_m_s'])-
                               float(traces_by_policy['shadow'][t][group+'_tangent_weighted_m_s'])) for t in both]
                item['median_paired_tangent_change_mm_s']=None if not changes else float(np.median(changes))
                metrics.append(item)
    a.output_dir.mkdir(parents=True,exist_ok=True);save(a.output_dir/'pairs.csv',pairs);save(a.output_dir/'group_windows.csv',metrics)
    import matplotlib.pyplot as plt
    for pair in pairs:
        seed,case=pair['seed'],pair['case'];fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,constrained_layout=True)
        for i,policy in enumerate(('shadow','active')):
            trace=traces[(seed,case,policy)];times=sorted(t for t in trace if t<=2000.)
            for name in ('middle','ring','palm'):
                axes[i,0].plot(times,[float(trace[t][name+'_normal_N']) for t in times],label=name.title())
                axes[i,1].plot(times,[float('nan') if number(trace[t][name+'_tangent_weighted_m_s']) is None else
                                     1000*float(trace[t][name+'_tangent_weighted_m_s']) for t in times],label=name.title())
            for ax in axes[i]:
                ax.axvline(300,color='gray',linestyle='--',lw=1)
                gap=pair[policy+'_first_finger_gap_after_300_ms'];drift=pair[policy+'_first_drift_over25_ms']
                if gap is not None:ax.axvline(gap,color='red',linestyle=':',lw=1)
                if drift is not None:ax.axvline(drift,color='purple',linestyle='-.',lw=1)
                ax.grid(alpha=.2)
            axes[i,0].set_yscale('symlog',linthresh=.1);axes[i,0].set_ylim(bottom=0)
            axes[i,1].set_yscale('symlog',linthresh=1.);axes[i,1].set_ylim(bottom=0)
            axes[i,0].set_ylabel(f'{policy.title()}\nnormal load (N)')
            axes[i,1].set_ylabel(f'{policy.title()}\ntangential speed (mm/s)')
        axes[0,0].set_title('Normal contact load');axes[0,1].set_title('Force-weighted relative tangential speed')
        axes[0,0].legend(ncol=3,fontsize=8);axes[1,0].set_xlabel('Time after contact (ms)');axes[1,1].set_xlabel('Time after contact (ms)')
        fig.suptitle(f'Fixed-arm cuboid: seed {seed}, case {case}; red: contact gap, purple: drift > 25 mm')
        fig.savefig(a.output_dir/f'case_{seed}_{case}.png',dpi=160);plt.close(fig)
    for row in pairs:print(row,flush=True)


if __name__=='__main__':main()
