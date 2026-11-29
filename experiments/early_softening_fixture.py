"""Fixed-arm cuboid contact fixture for original/shadow/active finger softening."""
import argparse
from pathlib import Path
import numpy as np

from controllers.early_contact_softening import EarlyContactSoftening
from controllers.proximal_cushion import ProximalCushionClosure
from experiments.intercept_candidates import scenarios
from experiments.intercept_tracking import initial
from experiments.matched_contact_audit import DigitAudit
from experiments.mpc_ball_catch import run_case
from experiments.observed_long_arc import capture_center
from experiments.proximal_cushion_study import save
from experiments.shape_catch import box_launch
from scene_setup.scene import build_scene


def run_one(model,seed,case,pos,vel,policy,*,record_frame=None):
    audit=DigitAudit(model);hands=[];first=None
    dofs=[model.joint('hand/5').dofadr[0],model.joint('hand/9').dofadr[0]]
    positive=[0.,0.];full_count=[0,0];full_over=[0,0]
    def factory(m,h):
        obj=(ProximalCushionClosure(m,h,scale=1.) if policy=='original' else
             EarlyContactSoftening(m,h,scale=1.,shadow=policy=='shadow'))
        hands.append(obj);return obj
    def record(m,d,info):
        nonlocal first
        audit.record(m,d,info,None,None)
        if record_frame is not None:record_frame(m,d,info)
        onset=info['first_contact_s']
        if onset is None:return
        if first is None:first=np.concatenate((d.qpos.copy(),d.qvel.copy(),d.act.copy(),d.ctrl.copy()))
        if d.time-onset<=.200+1e-9:
            for i,x in enumerate(d.qfrc_actuator[dofs]):
                positive[i]=max(positive[i],float(x))
                if policy!='original' and hands[0].mix[i]>=1.-1e-9:
                    full_count[i]+=1;full_over[i]+=int(float(x)>hands[0].cap+1e-6)
    result,_,_=run_case(model,pos,vel,case,'fixed_fixture',seed,'static_contact',
        hand_controller_factory=factory,frame_observer=record,launch_rotation=box_launch(seed,case))
    result.update(policy=policy,**audit.summary(),**audit.contact_summary(),
        middle_peak_positive_joint_actuation_Nm=positive[0],ring_peak_positive_joint_actuation_Nm=positive[1],
        middle_full_mix_steps=full_count[0],ring_full_mix_steps=full_count[1],
        middle_full_mix_above_cap_steps=full_over[0],ring_full_mix_above_cap_steps=full_over[1])
    if policy=='original':result.update(softening_gated_steps=0,softening_applied_steps=0,softening_shadow=0)
    else:result.update(hands[0].diagnostics())
    return result,first


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,default=list(range(8)))
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if any(c not in range(12) for c in a.cases) or len(set(a.cases))!=len(a.cases) or len(set(a.seeds))!=len(a.seeds):
        p.error('Unique seeds and near fixture cases 0-11 required')
    m=build_scene('box');center=capture_center(initial(m));rows=[]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for case,kind,pos,vel in scenarios(center,m.opt.gravity,seed):
            if case not in a.cases:continue
            baseline,state=run_one(m,seed,case,pos,vel,'original');baseline['first_state_max_abs_diff']=0. if state is not None else None
            rows.append(baseline)
            if state is None:
                print(seed,case,'no hand contact',flush=True);save(a.output_dir/'trials.csv',rows);continue
            policies=['shadow','active']
            if (seed+case)%2:policies.reverse()
            for policy in policies:
                row,other=run_one(m,seed,case,pos,vel,policy)
                if other is None or len(other)!=len(state):raise AssertionError('Missing first-contact state')
                difference=float(np.max(np.abs(other-state)))
                if difference>1e-9 or row['first_contact_s']!=baseline['first_contact_s']:
                    raise AssertionError(f'Fixture first-contact mismatch {seed}/{case}/{policy}: {difference}')
                row['first_state_max_abs_diff']=difference;rows.append(row)
                print(seed,case,policy,'held',row['held'],'gated',row['softening_gated_steps'],
                      'applied',row['softening_applied_steps'],flush=True)
            save(a.output_dir/'trials.csv',rows)


if __name__=='__main__':main()
