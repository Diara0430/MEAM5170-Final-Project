"""Contact-point tangential relative-motion audit for matched fixed-arm catches."""
import argparse
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from controllers.contact_closure import ContactClosure
from controllers.hand import LeapHand
from experiments import early_softening_fixture
from experiments.intercept_candidates import scenarios
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


NAMES=('index','middle','ring','thumb','palm')


def tangential_speed(relative_velocity,normal):
    """接触点两物体的切向相对速度；不假定固定接触点是材料点。"""
    v=np.asarray(relative_velocity,dtype=float);n=np.asarray(normal,dtype=float)
    norm=float(np.linalg.norm(n))
    if norm<=1e-12:raise ValueError('Contact normal cannot be zero')
    n=n/norm
    return float(np.linalg.norm(v-n*(v@n)))


class ContactMotionAudit:
    def __init__(self,model):
        self.mapping=ContactClosure(model,LeapHand(model));self.rows=[]
        self.object_body=model.body('projectile').id

    def observe(self,model,data,t,onset,close,previous_velocity,reference):
        # mj_step 刚完成；接触及雅可比取求解本步所用的运动学数据，速度取步前保存值。
        ms=1000*(t-onset);groups=[dict(normal=0.,weighted=0.,vmax=0.,ratio=None,count=0) for _ in NAMES]
        force=np.empty(6);jo=np.empty((3,model.nv));jh=np.empty((3,model.nv))
        for i,c in enumerate(data.contact):
            if self.mapping.projectile not in (c.geom1,c.geom2) or c.efc_address<0:continue
            other=c.geom1 if c.geom2==self.mapping.projectile else c.geom2
            group=self.mapping.group.get(other)
            if group is None:continue
            mujoco.mj_contactForce(model,data,i,force)
            normal_load=max(0.,float(force[0]))
            if normal_load<.02:continue
            idx=4 if group==-1 else group
            mujoco.mj_jac(model,data,jo,None,c.pos,self.object_body)
            mujoco.mj_jac(model,data,jh,None,c.pos,model.geom_bodyid[other])
            relative=(jo-jh)@previous_velocity
            speed=tangential_speed(relative,c.frame[:3]);g=groups[idx]
            g['normal']+=normal_load;g['weighted']+=normal_load*speed;g['vmax']=max(g['vmax'],speed);g['count']+=1
            if normal_load>=.1 and c.friction[0]>1e-9:
                ratio=float(np.linalg.norm(force[1:3])/(c.friction[0]*normal_load))
                g['ratio']=ratio if g['ratio'] is None else max(g['ratio'],ratio)
        row=dict(ms=round(ms,5),loaded_mask=sum(1<<i for i,g in enumerate(groups) if g['count']),
                 time_s=float(t),contact_count=sum(g['count'] for g in groups))
        for i,name in enumerate(NAMES):
            g=groups[i];row[name+'_normal_N']=g['normal'];row[name+'_contacts']=g['count']
            row[name+'_tangent_weighted_m_s']=None if not g['count'] else g['weighted']/g['normal']
            row[name+'_tangent_max_m_s']=None if not g['count'] else g['vmax']
            row[name+'_friction_ratio_max']=g['ratio']
        self.rows.append(row)


def run_one(model,seed,case,pos,vel,policy):
    audit=ContactMotionAudit(model);original=early_softening_fixture.run_case
    events=dict(first_floor_ms=None,first_finger_gap_after_300_ms=None,first_drift_over25_ms=None)
    def frame(m,d,info):
        onset=info['first_contact_s']
        if onset is None:return
        ms=1000*(float(d.time)-onset)
        if info['floor'] and events['first_floor_ms'] is None:events['first_floor_ms']=ms
        if ms>=300.-1e-9:
            if not info['finger_contact'] and events['first_finger_gap_after_300_ms'] is None:
                events['first_finger_gap_after_300_ms']=ms
            if info['drift_mm']>25. and events['first_drift_over25_ms'] is None:
                events['first_drift_over25_ms']=ms
    def wrapper(*args,**kwargs):
        if kwargs.get('step_observer') is not None:raise ValueError('Unexpected existing step observer')
        kwargs['step_observer']=audit.observe
        return original(*args,**kwargs)
    with patch.object(early_softening_fixture,'run_case',wrapper):
        row,state=early_softening_fixture.run_one(model,seed,case,pos,vel,policy,record_frame=frame)
    row.update(events)
    return row,state,audit.rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if any(c not in range(12) for c in a.cases) or len(set(a.cases))!=len(a.cases) or len(set(a.seeds))!=len(a.seeds):
        p.error('Unique seeds and cases 0-11 required')
    m=build_scene('box');center=capture_center(initial(m));trials=[];frames=[]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for case,kind,pos,vel in scenarios(center,m.opt.gravity,seed):
            if case not in a.cases:continue
            baseline,state,bframes=run_one(m,seed,case,pos,vel,'shadow');baseline['first_state_max_abs_diff']=0. if state is not None else None
            trials.append(baseline)
            if state is None:
                print(seed,case,'no hand contact',flush=True);save(a.output_dir/'trials.csv',trials);continue
            active,other,aframes=run_one(m,seed,case,pos,vel,'active')
            if other is None or len(state)!=len(other):raise AssertionError('Missing first-contact state')
            difference=float(np.max(np.abs(state-other)))
            if difference>1e-9 or active['first_contact_s']!=baseline['first_contact_s']:
                raise AssertionError(f'First-contact mismatch: {difference}')
            active['first_state_max_abs_diff']=difference;trials.append(active)
            for policy,items in (('shadow',bframes),('active',aframes)):
                previous=None
                for f in items:
                    step=round(f['ms']/(1000*m.opt.timestep));mask=f['loaded_mask']
                    if step%5==0 or mask!=previous:
                        frames.append(dict(seed=seed,case=case,policy=policy,**f))
                    previous=mask
            save(a.output_dir/'trials.csv',trials);save(a.output_dir/'frames.csv',frames)
            print(seed,case,'shadow held',baseline['held'],'active held',active['held'],
                  'first-state difference',difference,flush=True)


if __name__=='__main__':main()
