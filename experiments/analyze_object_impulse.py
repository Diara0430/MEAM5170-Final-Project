"""Summarize per-step simulated object impulse and residuals in matched trials."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def save(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(rows,lo,hi):
    sample=[r for r in rows if lo<=float(r['ms'])<hi]
    if not sample:return None
    dt=np.asarray([float(r['dt_s']) for r in sample]);out=dict(start_ms=lo,end_ms=hi,samples=len(sample),
        observed_ms=1000.*float(dt.sum()),max_normal_load_N=max(float(r['normal_load_sum_N']) for r in sample),
        summed_normal_impulse_Ns=float(sum(float(r['normal_load_sum_N'])*d for r,d in zip(sample,dt))),
        max_net_contact_force_N=max(float(r['contact_force_N']) for r in sample),
        max_contact_torque_Nm=max(float(r['contact_torque_Nm']) for r in sample),
        max_linear_residual_Ns=max(float(r['linear_residual_Ns']) for r in sample),
        max_angular_residual_Nms=max(float(r['angular_residual_Nms']) for r in sample),
        max_contact_constraint_force_error_N=max(float(r['contact_vs_constraint_force_N']) for r in sample),
        max_contact_constraint_torque_error_Nm=max(float(r['contact_vs_constraint_torque_Nm']) for r in sample),
        angular_residual_sum_Nms=sum(float(r['angular_residual_Nms']) for r in sample),
        angular_momentum_step_change_sum_Nms=sum(float(r['delta_h_Nms']) for r in sample),
        max_unmodeled_generalized_force_norm=max(float(r['unmodeled_generalized_force_norm']) for r in sample),
        no_loaded_steps=sum(int(r['loaded_contact_count'])==0 for r in sample))
    # 力矩和力是向量；每步模长之和不等于净冲量的模。
    for label,column,weighted in [('contact_linear_impulse','contact_f',True),('contact_angular_impulse','contact_tau',True),
                                  ('delta_linear_momentum','delta_p',False),('delta_angular_momentum','delta_h',False),
                                  ('linear_balance_residual','residual_p',False),('angular_balance_residual','residual_h',False)]:
        vec=np.array([sum(float(r[column+'_'+axis])*(d if weighted else 1.) for r,d in zip(sample,dt)) for axis in 'xyz'])
        out[label+'_norm']=float(np.linalg.norm(vec))
        for axis,value in zip('xyz',vec):out[label+'_'+axis]=float(value)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    rows=read(a.input_dir/'impulses.csv');trials=read(a.input_dir/'trials.csv');group=defaultdict(list)
    for r in rows:group[(r['capture'],r['policy'])].append(r)
    results=[]
    for trial in trials:
        key=(trial['capture'],trial['policy']);items=sorted(group[key],key=lambda x:float(x['ms']))
        if len(items)!=int(trial['frames']):raise ValueError(f'Unexpected sample count {key}')
        for lo,hi in ((0.,100.),(100.,300.),(300.,500.)):
            stat=summarize(items,lo,hi)
            if stat:results.append(dict(seed=trial['seed'],case=trial['case'],profile=trial['profile'],
                capture=trial['capture'],policy=trial['policy'],held=trial['held'],floor_s=trial['floor_s'],**stat))
    save(a.output_dir/'windows.csv',results)
    if group:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True,constrained_layout=True)
        capture=sorted({int(k[0]) for k in group})[0]
        orig=group[(str(capture),'original')];active=group[(str(capture),'active')]
        stop=min(max(float(x['ms']) for x in orig),max(float(x['ms']) for x in active),500.)
        for name,color in [('original','#317ca1'),('active','#dc8040')]:
            g=[x for x in group[(str(capture),name)] if float(x['ms'])<=stop];t=[float(x['ms']) for x in g]
            for ax,col in zip(axes,('normal_load_sum_N','contact_force_N','contact_torque_Nm')):
                ax.plot(t,[float(x[col]) for x in g],label=name.title(),color=color)
        axes[0].set_ylabel('Sum normal loads (N)');axes[1].set_ylabel('Net contact force (N)')
        axes[2].set_ylabel('Net contact torque (N m)');axes[2].set_xlabel('Time after first contact (ms)')
        for ax in axes:ax.grid(alpha=.2);ax.legend()
        fig.suptitle('Matched object contact dynamics (simulation)')
        fig.savefig(a.output_dir/'impulse_comparison.png',dpi=160);plt.close(fig)
    print('trials',len(trials),'physics samples',len(rows),'window summaries',len(results),flush=True)


if __name__=='__main__':main()
