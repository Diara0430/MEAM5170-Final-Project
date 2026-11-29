"""Matched original/shadow/active comparison for contact-gated proximal softening."""
import argparse
from pathlib import Path
from unittest.mock import patch

from controllers.early_contact_softening import EarlyContactSoftening
from experiments import matched_contact_audit,matched_proximal
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


def run_policy(model,seed,case,pos,vel,profile,policy,capture):
    hands=[];audits=[]
    class EffortAudit(matched_contact_audit.DigitAudit):
        def __init__(self,m):
            super().__init__(m);self.prox_dofs=[m.joint('hand/5').dofadr[0],m.joint('hand/9').dofadr[0]]
            self.positive_peaks=[0.,0.];self.absolute_peaks=[0.,0.]
            self.full_peak=[0.,0.];self.full_count=[0,0];self.full_over=[0,0];audits.append(self)
        def record(self,m,d,info,observer,tracker):
            super().record(m,d,info,observer,tracker)
            if info['first_contact_s'] is not None and d.time-info['first_contact_s']<=.200+1e-9:
                # qfrc_actuator 是关节传动汇总后的实际仿真驱动力矩；actuator_force 可是未限幅的伺服输出。
                for i,x in enumerate(d.qfrc_actuator[self.prox_dofs]):
                    self.positive_peaks[i]=max(self.positive_peaks[i],float(x))
                    self.absolute_peaks[i]=max(self.absolute_peaks[i],abs(float(x)))
                    if hands and hands[0].mix[i]>=1.-1e-9:
                        self.full_count[i]+=1;self.full_peak[i]=max(self.full_peak[i],float(x))
                        self.full_over[i]+=int(float(x)>hands[0].cap+1e-6)
    def make_hand(m,h,*,scale):
        hand=EarlyContactSoftening(m,h,scale=scale,shadow=policy=='shadow')
        hands.append(hand);return hand
    with patch.object(matched_contact_audit,'DigitAudit',EffortAudit):
        if policy=='original':
            row,_,frames=matched_contact_audit.run_one(model,seed,case,pos,vel,profile,1.,capture)
        else:
            with patch.object(matched_proximal,'ProximalCushionClosure',make_hand):
                row,_,frames=matched_contact_audit.run_one(model,seed,case,pos,vel,profile,1.,capture)
    row.update(policy=policy)
    row.update(middle_peak_positive_joint_actuation_Nm=audits[0].positive_peaks[0],ring_peak_positive_joint_actuation_Nm=audits[0].positive_peaks[1],
               middle_peak_absolute_joint_actuation_Nm=audits[0].absolute_peaks[0],ring_peak_absolute_joint_actuation_Nm=audits[0].absolute_peaks[1],
               middle_full_mix_steps=audits[0].full_count[0],ring_full_mix_steps=audits[0].full_count[1],
               middle_full_mix_peak_positive_Nm=audits[0].full_peak[0],ring_full_mix_peak_positive_Nm=audits[0].full_peak[1],
               middle_full_mix_above_cap_steps=audits[0].full_over[0],ring_full_mix_above_cap_steps=audits[0].full_over[1])
    if hands:row.update(hands[0].diagnostics())
    else:row.update(softening_gated_steps=0,softening_full_steps=0,softening_applied_steps=0,
                    softening_max_requested_reduction_Nm=0.,softening_cap_Nm=None,softening_shadow=0)
    return row,frames


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,default=list(range(8)))
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if any(c not in range(8) for c in a.cases) or any(len(set(x))!=len(x) for x in (a.seeds,a.cases,a.profiles)):
        p.error('Unique seeds, cases 0-7 and profiles required')
    m=build_scene('box');center=capture_center(initial(m));trials=[];frames=[]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,m.opt.gravity,seed):
            if case not in a.cases:continue
            for profile in a.profiles:
                base,capture,_=matched_contact_audit.run_one(m,seed,case,pos,vel,profile,1.)
                base['policy']='captured';trials.append(base)
                print(seed,case,profile,'capture accepted',base['accepted'],flush=True)
                if not base['accepted'] or capture['first_contact'] is None:
                    save(a.output_dir/'trials.csv',trials);continue
                # 平衡分支顺序以减少系统负荷和计时漂移对某一方案的偏向。
                policies=['original','shadow','active'];shift=(seed+case+(profile=='noisy'))%3
                for policy in policies[shift:]+policies[:shift]:
                    row,trace=run_policy(m,seed,case,pos,vel,profile,policy,capture)
                    if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9:
                        raise AssertionError('First-contact state mismatch')
                    if row['first_contact_s']!=base['first_contact_s'] or not row['accepted']:
                        raise AssertionError('Acceptance or contact differs')
                    if policy=='shadow' and row['softening_applied_steps']!=0:raise AssertionError('Shadow applied commands')
                    trials.append(row);previous=None
                    for f in trace:
                        state=tuple(f[k] for k in ('loaded_mask','stable_opposed','raw_finger_contact','floor'))
                        step=round(f['ms']/(1000*m.opt.timestep))
                        if step%5==0 or state!=previous:
                            frames.append(dict(seed=seed,case=case,profile=profile,policy=policy,**f))
                        previous=state
                    print(seed,case,profile,policy,'held',row['held'],'qualified',row['qualified'],
                          'gated',row['softening_gated_steps'],'applied',row['softening_applied_steps'],flush=True)
                save(a.output_dir/'trials.csv',trials);save(a.output_dir/'frames.csv',frames)


if __name__=='__main__':main()
