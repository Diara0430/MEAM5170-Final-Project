"""Record joint accelerations around a paired, fixed-timing hold intervention.

Acceleration uses consecutive post-step velocities, exactly as the simulator
score does for all steps except the very first step, which has no recorded
predecessor. No controller command or physics settings are changed.
"""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from controllers import timing
from experiments import contact_preview, hold_contact_dense_trace
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene


def save(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--case',type=int,required=True)
    p.add_argument('--shape',choices=('box','rock'),required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    timing.set_mode('fixed'); model=build_scene(args.shape)
    center=capture_center(initial(model))
    case,pos,vel,*_=next(x for x in throws(center,model.opt.gravity,args.seed) if x[0]==args.case)
    hold_contact_dense_trace.TRACE_ROOT=args.output_dir
    results=[];plot_rows={};phases=[]
    for policy in ('shadow','active','shadow_repeat'):
        raw=[];real=contact_preview.run_case
        dofs=[model.joint(f'joint{i}').dofadr[0] for i in range(1,8)]
        def wrapper(*a,**kw):
            original=kw['frame_observer']
            def frame(m,d,info):
                raw.append((float(d.time),d.qvel[dofs].copy(),info['first_contact_s']))
                original(m,d,info)
            kw['frame_observer']=frame
            return real(*a,**kw)
        with patch.object(contact_preview,'run_case',wrapper):
            trial=hold_contact_dense_trace.trial(model,args.seed,case,pos,vel,args.shape,policy)
        onset=trial['first_contact_s']; dt=model.opt.timestep
        if onset is None:raise ValueError('Case did not contact the hand')
        rows=[]
        for previous,current in zip(raw,raw[1:]):
            post,velocity,_=current
            if abs(post-previous[0]-dt)>1e-8:raise ValueError('Missing physics step')
            acceleration=(velocity-previous[1])/dt
            pre=post-dt; relative_ms=1000*(pre-onset)
            selection=trial['selection_ms']
            phase=('pre_contact' if relative_ms < -.00001 else
                   'first_contact_step' if relative_ms < 1000*dt-.00001 else
                   'after_selection' if selection is not None and relative_ms>=selection+1000*dt-.00001
                   else 'post_contact_before_selection')
            idx=int(np.argmax(np.abs(acceleration)))
            rows.append(dict(policy=policy,time_s=post,pre_step_ms=round(relative_ms,5),phase=phase,
                             joint=idx+1,signed_accel_rad_s2=float(acceleration[idx]),
                             max_abs_accel_rad_s2=float(abs(acceleration[idx])),
                             **{f'joint{i+1}_accel':float(a) for i,a in enumerate(acceleration)}))
        peak=max(rows,key=lambda x:x['max_abs_accel_rad_s2'])
        if abs(peak['max_abs_accel_rad_s2']-float(trial['peak_accel']))>1e-7:
            raise AssertionError('Recorded trace does not explain reported peak')
        results.append(dict(**trial,peak_pre_step_ms=peak['pre_step_ms'],peak_phase=peak['phase'],
                            peak_joint=peak['joint'],peak_signed_accel=peak['signed_accel_rad_s2']))
        for phase in ('pre_contact','first_contact_step','post_contact_before_selection','after_selection'):
            subset=[r for r in rows if r['phase']==phase]
            if not subset:continue
            peak_phase=max(subset,key=lambda r:r['max_abs_accel_rad_s2'])
            phases.append(dict(policy=policy,phase=phase,steps=len(subset),
                               peak_accel=peak_phase['max_abs_accel_rad_s2'],
                               peak_joint=peak_phase['joint'],peak_pre_step_ms=peak_phase['pre_step_ms'],
                               steps_over4=sum(r['max_abs_accel_rad_s2']>4 for r in subset)))
        save(args.output_dir/f'{policy}_acceleration.csv',rows)
        plot_rows[policy]=rows
        print(policy,'held',trial['held'],'qualified',trial['qualified'],
              'peak',round(peak['max_abs_accel_rad_s2'],4),'joint',peak['joint'],
              'at',peak['pre_step_ms'],'ms',peak['phase'],flush=True)
    save(args.output_dir/'peaks.csv',results)
    save(args.output_dir/'phase_summary.csv',phases)
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,constrained_layout=True)
    for policy,color in (('shadow','#296a9e'),('active','#dc7130')):
        subset=[r for r in plot_rows[policy] if -100<=r['pre_step_ms']<=900]
        ts=[r['pre_step_ms'] for r in subset]
        axes[0].plot(ts,[r['max_abs_accel_rad_s2'] for r in subset],label=policy,color=color)
        axes[1].plot(ts,[r['joint6_accel'] for r in subset],label=policy,color=color)
    axes[0].axhline(4,color='gray',linestyle='--',label='4 rad/s² limit')
    axes[1].axhline(4,color='gray',linestyle='--');axes[1].axhline(-4,color='gray',linestyle='--')
    for ax in axes:
        ax.axvline(0,color='black',alpha=.5,linestyle=':',label='First contact')
        selection=results[0]['selection_ms']
        if selection is not None:
            ax.axvline(selection,color='purple',alpha=.5,linestyle=':',label=f'Selection at {selection} ms')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Maximum joint acceleration\n(rad/s²)');axes[0].legend(loc='upper right')
    axes[1].set_ylabel('Joint 6 acceleration\n(rad/s²)');axes[1].set_xlabel('Pre-step time relative to first contact (ms)')
    axes[0].set_title(f'{args.shape.capitalize()} case {args.case}: joint acceleration')
    fig.savefig(args.output_dir/'acceleration_timeline.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':main()
