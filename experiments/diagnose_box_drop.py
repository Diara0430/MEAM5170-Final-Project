"""Measure contact mechanics and joint motion in the normal cuboid catch, without replay."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
from experiments import contact_preview
from experiments.contact_tangential_audit import ContactMotionAudit, NAMES
from experiments.drop_monitor import DropMonitor
from experiments.intercept_tracking import initial
from experiments.matched_contact_audit import DigitAudit
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from experiments.shape_catch import simulate
from scene_setup.scene import build_scene


def run_one(model,seed,case,pos,vel,profile):
    digit=DigitAudit(model); motion=ContactMotionAudit(model); drop=DropMonitor(model.opt.timestep)
    joint_names=('hand/1','hand/5','hand/9');joint_rows=[]
    original=contact_preview.run_case
    def instrumented(*args,**kwargs):
        existing=kwargs.get('step_observer')
        def touch(*a):
            if existing is not None:existing(*a)
            motion.observe(*a)
        kwargs['step_observer']=touch
        return original(*args,**kwargs)
    def frame(m,d,info,observer,tracker):
        digit.record(m,d,info,observer,tracker)
        palm=d.body('hand/palm_lower');obj=d.body('projectile')
        drop.record(d.time,info['first_contact_s'],info['floor'],info['finger_contact'],info['drift_mm'],
                    palm.xpos,palm.xmat.reshape(3,3),obj.xpos,obj.xmat.reshape(3,3))
        if info['first_contact_s'] is not None:
            row=dict(ms=1000*(float(d.time)-info['first_contact_s']))
            for name,label in zip(joint_names,('index','middle','ring')):
                row[label+'_q_rad']=float(d.joint(name).qpos[0])
                row[label+'_v_rad_s']=float(d.joint(name).qvel[0])
            joint_rows.append(row)
    # 接触速度取物理步之前的速度；力取刚求解完成的物理步，保持原来控制流程。
    with patch.object(contact_preview,'run_case',instrumented):
        result=simulate(model,seed,case,pos,vel,profile,'pose',record_frame=frame)
    return result,drop,digit,motion,joint_rows


def summarize(result,drop,digit,motion):
    d=drop.summary();frames=digit.frames;early=[r for r in frames if 0<=r['ms']<=100.0001]
    late=[r for r in frames if 300<=r['ms']<=800.0001]
    tang=[r for r in motion.rows if 0<=r['ms']<=200.0001]
    loaded=[r['ms'] for r in frames if r['loaded_mask']]
    first_gap=next((r['ms'] for r in frames if r['ms']>=300 and not r['raw_finger_contact']),None)
    out=dict(accepted=result['accepted'],held=result['held'],qualified=result['qualified'],
        first_contact_s=result['first_contact_s'],floor_after_contact=d['floor_after_contact'],
        qp_calls=result.get('qp_calls'),qp_overruns=result.get('qp_overruns'),
        plans_applied=result.get('plans_applied'),deadline_misses=result.get('deadline_misses'),
        first_application_s=result.get('first_application_s'),
        floor_before_contact=d['floor_before_contact'],first_floor_s=d['first_floor_s'],
        observed_after_contact_s=d['observed_after_contact_s'],complete=d['observation_complete'],
        max_hold_drift_mm=d['max_drift_mm'],longest_finger_gap_ms=d['longest_finger_gap_ms'],
        first_gap_after_300_ms=first_gap,last_loaded_ms=max(loaded) if loaded else None,
        stable_opposed_fraction_first100=None if not early else float(np.mean([r['stable_opposed'] for r in early])),
        stable_opposed_fraction_300_800=None if not late else float(np.mean([r['stable_opposed'] for r in late])),
        frames_300_800=len(late),**digit.summary())
    for name in NAMES:
        out[name+'_peak_normal_first100_N']=max((r[name+'_normal_N'] for r in early),default=None)
        ratios=[r[name+'_friction_ratio_max'] for r in tang if r[name+'_friction_ratio_max'] is not None]
        speeds=[r[name+'_tangent_max_m_s'] for r in tang if r[name+'_tangent_max_m_s'] is not None]
        out[name+'_max_friction_ratio_first200']=max(ratios,default=None)
        out[name+'_max_tangent_speed_first200_m_s']=max(speeds,default=None)
    return out


def plot(directory,digit,motion,joints):
    if not digit.frames:return
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True,constrained_layout=True)
    rows=[r for r in digit.frames if r['ms']<=800.]; x=[r['ms'] for r in rows]
    for name in NAMES:
        axes[0].plot(x,[r[name+'_normal_N'] for r in rows],label=name.title())
    axes[0].set_ylabel('Normal force (N)');axes[0].legend(ncol=5,fontsize=8)
    rows2=[r for r in motion.rows if r['ms']<=800.];t=[r['ms'] for r in rows2]
    for name in NAMES:
        axes[1].plot(t,[r[name+'_tangent_max_m_s'] for r in rows2],label=name.title())
    axes[1].set_ylabel('Tangential speed (m/s)')
    rows3=[r for r in joints if r['ms']<=800.];t=[r['ms'] for r in rows3]
    for name in ('index','middle','ring'):
        axes[2].plot(t,[r[name+'_q_rad'] for r in rows3],label=name.title())
    axes[2].set_ylabel('Proximal joint (rad)');axes[2].set_xlabel('Time after first hand contact (ms)')
    axes[2].legend(ncol=3,fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('Cuboid catch: contact and finger motion');fig.savefig(directory/'contact_analysis.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--cases',nargs='+',type=int,required=True);p.add_argument('--profile',choices=('normal','noisy'),default='normal')
    p.add_argument('--repeats',type=int,default=1);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
    if not 1<=a.repeats<=10 or any(c not in range(8) for c in a.cases):p.error('Use 1-10 repeats and cases 0-7')
    a.output_dir.mkdir(parents=True,exist_ok=True);m=build_scene('box');center=capture_center(initial(m));trials=[]
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,m.opt.gravity,seed):
            if case not in a.cases:continue
            for repeat in range(a.repeats):
                result,drop,digit,motion,joints=run_one(m,seed,case,pos,vel,a.profile)
                directory=a.output_dir/f'seed{seed}_case{case}_{a.profile}_r{repeat+1}';directory.mkdir(parents=True,exist_ok=True)
                summary=dict(seed=seed,case=case,profile=a.profile,repeat=repeat+1,**summarize(result,drop,digit,motion))
                trials.append(summary);drop.save(directory)
                if digit.frames:save(directory/'digit_contacts.csv',digit.frames)
                if motion.rows:save(directory/'tangential_contacts.csv',motion.rows)
                if joints:save(directory/'proximal_joints.csv',joints)
                plot(directory,digit,motion,joints);save(a.output_dir/'trials.csv',trials)
                print(seed,case,a.profile,'repeat',repeat+1,'held',result['held'],'floor',summary['floor_after_contact'],
                      'last loaded ms',summary['last_loaded_ms'],'gap ms',summary['first_gap_after_300_ms'],flush=True)


if __name__=='__main__':main()
