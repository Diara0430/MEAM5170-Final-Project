"""Diagnose digit contact and loading in first-contact-matched cuboid replays."""
import argparse
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from controllers.contact_closure import ContactClosure
from controllers.hand import LeapHand
from experiments import matched_proximal
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import MotionAudit, save
from scene_setup.scene import build_scene


NAMES=('index','middle','ring','thumb','palm')


class DigitAudit(MotionAudit):
    def __init__(self,model):
        super().__init__(model)
        self.contact=ContactClosure(model,LeapHand(model))
        self.frames=[];self.previous_mask=None;self.streak=0

    def record(self,model,data,info,observer,tracker):
        super().record(model,data,info,observer,tracker)
        onset=info['first_contact_s']
        if onset is None:return
        ms=1000*(float(data.time)-onset)
        loads=np.zeros(5);ratios=np.full(5,np.nan);contacts=[];wrench=np.empty(6)
        center=data.body('projectile').xipos.copy()
        for i,c in enumerate(data.contact):
            if self.contact.projectile not in (c.geom1,c.geom2) or c.efc_address<0:continue
            second=c.geom2==self.contact.projectile
            other=c.geom1 if second else c.geom2
            group=self.contact.group.get(other)
            if group is None:continue
            index=4 if group==-1 else group
            mujoco.mj_contactForce(model,data,i,wrench)
            fn=max(0.,float(wrench[0]));loads[index]+=fn
            if fn>=.02:
                normal=np.array(c.frame[:3])*(1. if second else -1.)
                contacts.append((group,c.pos.copy()-center,normal))
            # 切向力比仅为接触求解器的诊断，不能单凭它判定真实滑动。
            if fn>=.1 and c.friction[0]>1e-9:
                ratio=float(np.linalg.norm(wrench[1:3])/(c.friction[0]*fn))
                ratios[index]=ratio if np.isnan(ratios[index]) else max(ratios[index],ratio)
        opposed=any(a!=b and ra@rb<0 and na@nb<-.5
                    for (a,ra,na),(b,rb,nb) in combinations(contacts,2))
        self.streak=self.streak+1 if opposed else 0
        mask=sum(1<<i for i,x in enumerate(loads) if x>=.02)
        finger_mask=mask&15
        row=dict(ms=round(ms,5),finger_mask=finger_mask,loaded_mask=mask,
                 opposed=int(opposed),stable_opposed=int(self.streak*model.opt.timestep>=.006-1e-10),
                 raw_finger_contact=int(info['finger_contact']),floor=int(info['floor']),drift_mm=float(info['drift_mm']))
        for i,name in enumerate(NAMES):
            row[name+'_normal_N']=float(loads[i]);row[name+'_friction_ratio']=None if np.isnan(ratios[i]) else float(ratios[i])
        self.frames.append(row)

    def contact_summary(self):
        later=[r for r in self.frames if 300.-1e-7<=r['ms']<=800.+1e-7]
        first_gap=next((r for r in later if not r['raw_finger_contact']),None)
        out=dict(contact_audit_frames=len(self.frames),window_frames_300_800=len(later),
                 first_gap_300_800_ms=None if first_gap is None else first_gap['ms'],
                 stable_opposition_fraction_300_800=None if not later else np.mean([r['stable_opposed'] for r in later]))
        for i,name in enumerate(NAMES):
            out[name+'_loaded_fraction_300_800']=None if not later else np.mean([bool(r['loaded_mask']&(1<<i)) for r in later])
            out[name+'_mean_normal_N_300_800']=None if not later else np.mean([r[name+'_normal_N'] for r in later])
        return out


def run_one(model,seed,case,pos,vel,profile,scale,capture=None):
    holder=[]
    def make_audit(m):
        obj=DigitAudit(m);holder.append(obj);return obj
    with patch.object(matched_proximal,'MotionAudit',make_audit):
        row,stored=matched_proximal.run_one(model,seed,case,pos,vel,profile,scale,capture)
    audit=holder[0];row.update(audit.contact_summary())
    return row,stored,audit.frames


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
                baseline,capture,_=run_one(m,seed,case,pos,vel,profile,1.)
                trials.append(baseline)
                print(seed,case,profile,'capture',baseline['accepted'],flush=True)
                if not baseline['accepted'] or capture['first_contact'] is None:
                    save(a.output_dir/'trials.csv',trials);continue
                for scale in (1.,.75):
                    row,_,trace=run_one(m,seed,case,pos,vel,profile,scale,capture)
                    if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9:
                        raise AssertionError('First-contact mismatch')
                    if row['first_contact_s']!=baseline['first_contact_s'] or not row['accepted']:
                        raise AssertionError('Acceptance or contact changed during replay')
                    trials.append(row)
                    # 每 10 ms 采样，并保留承载组、对向接触、原始接触或落地状态的全部变化。
                    previous=None
                    for f in trace:
                        state=tuple(f[k] for k in ('loaded_mask','stable_opposed','raw_finger_contact','floor'))
                        step=round(f['ms']/(1000*m.opt.timestep))
                        if step%5==0 or state!=previous:
                            frames.append(dict(seed=seed,case=case,profile=profile,scale=scale,**f))
                        previous=state
                    print(seed,case,profile,'scale',scale,'held',row['held'],
                          'finger-gap-ms',row['first_gap_300_800_ms'],flush=True)
                save(a.output_dir/'trials.csv',trials);save(a.output_dir/'frames.csv',frames)


if __name__=='__main__':main()
