"""Detailed matched contact-phase audit; no viewer and no controller deployment."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
from controllers.contact_phase_closure import ContactPhaseClosure
from experiments import contact_preview, matched_contact_audit, matched_contact_phase
from experiments.contact_tangential_audit import ContactMotionAudit
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


POLICIES=('original','shadow','active','original_repeat')


def run_branch(model,seed,case,pos,vel,profile,policy,capture,*,observation_s=.8):
    if not np.isfinite(observation_s) or not 0. < observation_s <= 2.3:
        raise ValueError("observation_s must be in (0, 2.3]")
    motion=ContactMotionAudit(model);joints=[];hands=[]
    original=contact_preview.run_case
    class TracePhase(ContactPhaseClosure):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);hands.append(self)
    class TraceDigits(matched_contact_audit.DigitAudit):
        def __init__(self, model):
            super().__init__(model);self.hold_rotation_reference=None
        def record(self,m,d,info,observer,tracker):
            super().record(m,d,info,observer,tracker)
            onset=info['first_contact_s']
            if onset is None or d.time-onset>observation_s+1e-8:return
            palm=d.body('hand/palm_lower');obj=d.body('projectile')
            palm_rotation=palm.xmat.reshape(3,3)
            rel=palm_rotation.T@(obj.xpos-palm.xpos)
            relative_rotation=palm_rotation.T@obj.xmat.reshape(3,3)
            if d.time-onset>=.3-1e-9 and self.hold_rotation_reference is None:
                self.hold_rotation_reference=relative_rotation.copy()
            angle=None if self.hold_rotation_reference is None else float(np.degrees(np.arccos(np.clip((np.trace(self.hold_rotation_reference.T@relative_rotation)-1.)/2.,-1.,1.))))
            row=dict(hold_rotation_deg=angle,ms=1000.*(float(d.time)-onset),finger_contact=int(info['finger_contact']),
                     floor=int(info['floor']),drift_mm=float(info['drift_mm']),
                     obj_palm_x_mm=1000.*float(rel[0]),obj_palm_y_mm=1000.*float(rel[1]),
                     obj_palm_z_mm=1000.*float(rel[2]))
            for label,idx in (('middle',5),('ring',9)):
                j=m.joint(f'hand/{idx}'); actuator=m.actuator(f'hand/{idx}').id
                row[label+'_q_rad']=float(d.qpos[j.qposadr[0]])
                row[label+'_v_rad_s']=float(d.qvel[j.dofadr[0]])
                row[label+'_actuation_Nm']=float(d.qfrc_actuator[j.dofadr[0]])
                row[label+'_target_rad']=float(d.ctrl[actuator])
            for i,label in enumerate(('middle','ring')):
                row[label+'_phase_s']=None if not hands else float(hands[0].phase[i])
                row[label+'_rate']=None if not hands else float(hands[0].rate[i])
            joints.append(row)
    def instrumented(*args,**kwargs):
        previous=kwargs.get('step_observer')
        def observe(*x):
            if previous is not None:previous(*x)
            if x[2]-x[3] <= observation_s+1e-8:motion.observe(*x)
        kwargs['step_observer']=observe
        return original(*args,**kwargs)
    # 与现有接触、手指、臂控制回调并行观测；不修改控制器反馈。
    with patch.object(contact_preview,'run_case',instrumented), \
         patch.object(matched_contact_audit,'DigitAudit',TraceDigits), \
         patch.object(matched_contact_phase,'ContactPhaseClosure',TracePhase):
        row,trace=matched_contact_phase.run_policy(model,seed,case,pos,vel,profile,policy,capture)
    return row,trace,motion.rows,joints


def diagnostic_summary(row,trace,motion,joints):
    load=[r['ms'] for r in motion if r['contact_count']>0]
    first_gap=next((r['ms'] for r in trace if r['ms']>=300.-1e-8 and not r['raw_finger_contact']),None)
    early=[r for r in trace if r['ms']<=100.+1e-8]
    out=dict(held=row['held'],qualified=row['qualified'],floor_s=row['floor_s'],
        first_contact_s=row['first_contact_s'],first_state_max_abs_diff=row['first_state_max_abs_diff'],
        last_loaded_within_800_ms=max(load) if load else None,first_finger_gap_after_300_ms=first_gap,
        stable_opposition_first100=None if not early else float(np.mean([r['stable_opposed'] for r in early])),
        phase_gated_steps=row['phase_gated_steps'],phase_modified_steps=row['phase_modified_steps'],
        middle_max_delay_ms=row['middle_max_delay_ms'],ring_max_delay_ms=row['ring_max_delay_ms'],
        deadline_misses=row['deadline_misses'],rebound_80_200_m_s=row['rebound_80_200_m_s'])
    for name in ('middle','ring'):
        speeds=[abs(r[name+'_v_rad_s']) for r in joints if r['ms']<=300.]
        torques=[abs(r[name+'_actuation_Nm']) for r in joints if r['ms']<=300.]
        tang=[r[name+'_tangent_max_m_s'] for r in motion if r['ms']<=300. and r[name+'_tangent_max_m_s'] is not None]
        out[name+'_peak_speed_first300_rad_s']=max(speeds,default=None)
        out[name+'_peak_abs_actuation_first300_Nm']=max(torques,default=None)
        out[name+'_peak_tangent_first300_m_s']=max(tang,default=None)
    return out


def plot_case(directory,traces,motions,joints,dt):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,1,figsize=(10,10),sharex=True,constrained_layout=True)
    for policy,color in [('original','#367ca1'),('active','#dc8040')]:
        tr=[x for x in traces[policy] if x['ms']<=800.]
        jo=joints[policy];mo=motions[policy]
        axes[0].plot([x['ms'] for x in tr],[x['middle_normal_N']+x['ring_normal_N']+x['palm_normal_N'] for x in tr],
                     label=policy.title(),color=color)
        axes[1].plot([x['ms'] for x in jo],[x['middle_v_rad_s'] for x in jo],label=policy.title(),color=color)
        axes[2].plot([x['ms']+1000.*dt for x in mo],[x['middle_tangent_max_m_s'] for x in mo],label=policy.title(),color=color)
        axes[3].plot([x['ms'] for x in jo],[x['obj_palm_z_mm'] for x in jo],label=policy.title(),color=color)
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Middle + ring + palm\nnormal load (N)')
    axes[1].set_ylabel('Middle proximal\nspeed (rad/s)')
    axes[2].set_ylabel('Middle contact\ntangential speed (m/s)')
    axes[3].set_ylabel('Object palm-frame\nz (mm)');axes[3].set_xlabel('Time after first contact (ms)')
    fig.suptitle('Matched cuboid contact-phase diagnostic');fig.savefig(directory/'comparison.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--case',type=int,choices=range(8),required=True)
    p.add_argument('--profile',choices=('normal','noisy'),required=True);p.add_argument('--captures',type=int,default=2)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if not 1<=a.captures<=10:p.error('captures must be 1-10')
    a.output_dir.mkdir(parents=True,exist_ok=True);m=build_scene('box');center=capture_center(initial(m))
    case,pos,vel,*_=next(x for x in throws(center,m.opt.gravity,a.seed) if x[0]==a.case);rows=[];captures=[]
    for attempt in range(a.captures):
        base,capture,_=matched_contact_audit.run_one(m,a.seed,case,pos,vel,a.profile,1.)
        eligible=bool(base['accepted'] and capture['first_contact'] is not None)
        captures.append(dict(seed=a.seed,case=a.case,profile=a.profile,capture=attempt+1,
                             eligible=int(eligible),accepted=base['accepted'],first_contact_s=base['first_contact_s'],held=base['held']))
        save(a.output_dir/'captures.csv',captures)
        if not eligible:
            print('capture',attempt+1,'ineligible',flush=True);continue
        folder=a.output_dir/f'capture_{attempt+1}';folder.mkdir(parents=True,exist_ok=True)
        traces={};motions={};jointmap={}
        shift=(attempt+a.seed+a.case)%len(POLICIES)
        for policy in POLICIES[shift:]+POLICIES[:shift]:
            row,trace,motion,joints=run_branch(m,a.seed,case,pos,vel,a.profile,policy,capture)
            if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or row['first_contact_s']!=base['first_contact_s'] or not row['accepted']:
                raise AssertionError(f'First-contact mismatch: {policy}')
            rows.append(dict(seed=a.seed,case=a.case,profile=a.profile,capture=attempt+1,policy=policy,
                             **diagnostic_summary(row,trace,motion,joints)))
            traces[policy]=trace;motions[policy]=motion;jointmap[policy]=joints
            if trace:save(folder/f'{policy}_digit.csv',trace)
            if motion:save(folder/f'{policy}_tangential.csv',motion)
            if joints:save(folder/f'{policy}_joints.csv',joints)
            print('capture',attempt+1,policy,'held',row['held'],'floor',row['floor_s'],
                  'first-state-diff',row['first_state_max_abs_diff'],flush=True)
        plot_case(folder,traces,motions,jointmap,m.opt.timestep);save(a.output_dir/'trials.csv',rows)
    print('completed captures',len(captures),'eligible',sum(r['eligible'] for r in captures),flush=True)


if __name__=='__main__':main()

