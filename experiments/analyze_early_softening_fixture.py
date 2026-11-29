"""Paired fixed-arm contact-fixture analysis for finger torque-reference softening."""
import argparse
import csv
from pathlib import Path
import numpy as np
from experiments.proximal_cushion_study import save
from experiments.shape_catch import box_launch


def number(x):return None if x in ('',None) else float(x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    with a.input.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    lookup={}
    for r in rows:
        key=(int(r['seed']),int(r['scenario']),r['policy'])
        if key in lookup:raise ValueError('Duplicate fixture trial')
        lookup[key]=r
    baselines=[r for r in rows if r['policy']=='original'];pairs=[]
    for base in baselines:
        seed,case=int(base['seed']),int(base['scenario'])
        if not int(base['contacted']):continue
        keys=[(seed,case,p) for p in ('original','shadow','active')]
        if any(k not in lookup for k in keys):raise ValueError('Missing matched fixture branch')
        for name,left,right in (('shadow_vs_original','original','shadow'),('active_vs_shadow','shadow','active')):
            b=lookup[(seed,case,left)];v=lookup[(seed,case,right)]
            if any(number(r['first_state_max_abs_diff']) is None or number(r['first_state_max_abs_diff'])>1e-9 for r in (b,v)):
                raise ValueError('First-contact mismatch')
            if int(lookup[(seed,case,'shadow')]['softening_applied_steps'])!=0:raise ValueError('Shadow changed commands')
            item=dict(seed=seed,case=case,spin_rad_s=float(np.linalg.norm(box_launch(seed,case)[1])),comparison=name,
                baseline_held=int(b['held']),variant_held=int(v['held']),
                baseline_qualified=int(b['qualified']),variant_qualified=int(v['qualified']),
                variant_gated_steps=int(v['softening_gated_steps']),variant_applied_steps=int(v['softening_applied_steps']),
                variant_middle_full_mix_steps=int(v['middle_full_mix_steps']),variant_ring_full_mix_steps=int(v['ring_full_mix_steps']),
                variant_middle_above_cap_steps=int(v['middle_full_mix_above_cap_steps']),
                variant_ring_above_cap_steps=int(v['ring_full_mix_above_cap_steps']))
            for key in ('rebound_0_80_m_s','rebound_80_200_m_s','peak_normal_first100ms_N',
                        'proximal_peak_speed_rad_s','drift_mm','peak_accel',
                        'middle_peak_positive_joint_actuation_Nm','ring_peak_positive_joint_actuation_Nm'):
                bv,vv=number(b[key]),number(v[key]);item['baseline_'+key]=bv;item['variant_'+key]=vv
                item['delta_'+key]=None if bv is None or vv is None else vv-bv
            pairs.append(item)
    summaries=[]
    for comparison in ('shadow_vs_original','active_vs_shadow'):
        group=[r for r in pairs if r['comparison']==comparison]
        item=dict(comparison=comparison,launches=len(baselines),contacted=sum(int(r['contacted']) for r in baselines),
            pairs=len(group),baseline_held=sum(r['baseline_held'] for r in group),variant_held=sum(r['variant_held'] for r in group),
            hold_gains=sum(not r['baseline_held'] and r['variant_held'] for r in group),
            hold_losses=sum(r['baseline_held'] and not r['variant_held'] for r in group),
            baseline_qualified=sum(r['baseline_qualified'] for r in group),variant_qualified=sum(r['variant_qualified'] for r in group),
            nonzero_action_cases=sum(r['variant_applied_steps']>0 for r in group),
            full_mix_joint_steps=sum(r['variant_middle_full_mix_steps']+r['variant_ring_full_mix_steps'] for r in group),
            full_mix_above_cap_joint_steps=sum(r['variant_middle_above_cap_steps']+r['variant_ring_above_cap_steps'] for r in group))
        for key in ('rebound_0_80_m_s','rebound_80_200_m_s','peak_normal_first100ms_N','proximal_peak_speed_rad_s',
                    'drift_mm','peak_accel','middle_peak_positive_joint_actuation_Nm','ring_peak_positive_joint_actuation_Nm'):
            values=[r['delta_'+key] for r in group if r['delta_'+key] is not None]
            item['median_delta_'+key]=None if not values else float(np.median(values))
            item['n_delta_'+key]=len(values)
        summaries.append(item)
    a.output_dir.mkdir(parents=True,exist_ok=True);save(a.output_dir/'pairs.csv',pairs);save(a.output_dir/'summary.csv',summaries)
    group=[r for r in pairs if r['comparison']=='active_vs_shadow']
    if group:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
        counts=[sum(int(r['held']) for r in rows if r['policy']==policy) for policy in ('original','shadow','active')]
        axes[0].bar(range(3),counts,color=['#557da6','#a4a4a4','#df8a3c'])
        axes[0].set_xticks(range(3),['Original','Shadow','Active']);axes[0].set_ylim(0,len(baselines)+.3)
        axes[0].set_ylabel('Fixture launches held');axes[0].set_title('Two-second retention')
        for ax,metric,label,unit in ((axes[1],'rebound_80_200_m_s','Outward speed, 80–200 ms','m/s'),
                                     (axes[2],'peak_normal_first100ms_N','Peak normal load, first 100 ms','N')):
            values=[r['delta_'+metric] for r in group if r['delta_'+metric] is not None]
            if values:
                ax.scatter(np.zeros(len(values)),values,alpha=.65)
                ax.plot([-.2,.2],[np.median(values)]*2,color='black',lw=2)
            ax.axhline(0,color='gray',lw=1);ax.set_xticks((0,),('Active - shadow',))
            ax.set_title(label);ax.set_ylabel(f'Paired change ({unit})')
        for ax in axes:ax.grid(axis='y',alpha=.2)
        fig.suptitle('Fixed-arm cuboid contact fixture; not active interception')
        fig.savefig(a.output_dir/'summary.png',dpi=160);plt.close(fig)
    for r in summaries:print(r,flush=True)


if __name__=='__main__':main()
