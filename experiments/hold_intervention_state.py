"""Capture observed intervention states during paired hold-tilt reruns."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from controllers import timing
from controllers.deadline_arm_filter import DeadlineArmFilter
from controllers.sphere_cage import SphereCageClosure
from experiments import contact_preview, shape_catch
from experiments.hold_feasible_select import choose
from experiments.hold_ik_pilot import prepare
from experiments.hold_tilt_shadow import SnapshotRecorder
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene


def primitive_state(obj):
    """Capture inspectable numerical and boolean controller fields."""
    state={}
    for name,value in vars(obj).items():
        if isinstance(value,np.ndarray):
            state[name]=value.copy()
        elif value is None or isinstance(value,(int,float,bool,np.number)):
            state[name]=np.asarray(np.nan if value is None else value)
    return state


def trial(model,seed,case,pos,vel,shape,policy,output):
    recorder=SnapshotRecorder(model);state={'plan':None,'hand':None,'captured':False,'applied':0}
    original_run=contact_preview.run_case
    original_command=DeadlineArmFilter.command
    original_hand_command=SphereCageClosure.command

    def hand_command(self,*args,**kwargs):
        state['hand']=self
        return original_hand_command(self,*args,**kwargs)

    def command(self,data,plan,t):
        selected=state['plan']
        if selected is not None and t>=selected.observation_time-1e-10:
            if not state['captured']:
                arrays={name:np.asarray(getattr(data,name)).copy() for name in
                        ('qpos','qvel','act','ctrl','qacc_warmstart','qfrc_applied','xfrc_applied')}
                arrays.update({'tracker_'+k:v for k,v in primitive_state(self).items()})
                if state['hand'] is None:raise RuntimeError('Missing hand controller')
                arrays.update({'hand_'+k:v for k,v in primitive_state(state['hand']).items()})
                arrays.update({'support_'+k:v for k,v in primitive_state(state['hand'].support).items()})
                arrays['support_loaded']=np.array(sorted(state['hand'].support.loaded),dtype=int)
                arrays['time']=np.array(float(data.time))
                np.savez_compressed(output/(policy+'_state.npz'),**arrays)
                state['captured']=True
            if policy=='active':
                plan=selected;state['applied']+=1
        return original_command(self,data,plan,t)

    def wrap(*args,**kwargs):
        previous=kwargs['step_observer']
        def both(m,d,t,onset,close,old_velocity,reference):
            previous(m,d,t,onset,close,old_velocity,reference)
            step=round((t-onset)/m.opt.timestep)
            if state['plan'] is not None or step not in recorder.steps:return
            recorder.observe(m,d,t,onset,close,old_velocity,reference)
            ms,contacts,palm,speed,omega=recorder.snapshots[-1]
            if len({c[0] for c in contacts})<2 or speed>.05 or omega>1.:return
            candidate,duration,_=choose(m,d,contacts,palm)
            if candidate is None:return
            _,plan,checks=prepare(m,d,candidate['palm_x_deg'],candidate['palm_y_deg'],duration)
            if checks['reason']!='ok':raise AssertionError('Inconsistent plan feasibility')
            state.update(plan=plan,selection_ms=ms,x=candidate['palm_x_deg'],
                         y=candidate['palm_y_deg'],duration=duration)
        kwargs['step_observer']=both
        return original_run(*args,**kwargs)

    with patch.object(contact_preview,'run_case',wrap),patch.object(DeadlineArmFilter,'command',command), \
         patch.object(SphereCageClosure,'command',hand_command):
        row=shape_catch.simulate(model,seed,case,pos,vel,'normal','support',shape=shape,spins=(2.,5.,10.))
    return dict(policy=policy,accepted=row['accepted'],held=row['held'],qualified=row['qualified'],
                drift_mm=row['drift_mm'],first_contact_s=row['first_contact_s'],
                selection_ms=state.get('selection_ms'),x_deg=state.get('x'),y_deg=state.get('y'),
                duration_s=state.get('duration'),state_captured=int(state['captured']),applied_steps=state['applied'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=1306)
    p.add_argument('--case',type=int,default=6)
    p.add_argument('--shape',choices=('box','rock'),default='rock')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True);timing.set_mode('fixed')
    model=build_scene(a.shape);center=capture_center(initial(model))
    case,pos,vel,*_=next(x for x in throws(center,model.opt.gravity,a.seed) if x[0]==a.case)
    rows=[trial(model,a.seed,case,pos,vel,a.shape,policy,a.output_dir)
          for policy in ('shadow','active','shadow_repeat')]
    with (a.output_dir/'trials.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    files=[a.output_dir/(policy+'_state.npz') for policy in ('shadow','active','shadow_repeat')]
    if not all(p.exists() for p in files):raise RuntimeError('No comparable intervention states')
    with np.load(files[0]) as baseline, np.load(files[1]) as active, np.load(files[2]) as repeat:
        if set(baseline.files)!=set(active.files) or set(baseline.files)!=set(repeat.files):
            raise ValueError('State keys differ')
        comparison=[]
        for key in sorted(baseline.files):
            left=baseline[key];right=active[key];other=repeat[key]
            if left.shape!=right.shape or left.shape!=other.shape:raise ValueError('State shapes differ')
            with np.errstate(invalid="ignore"):
                diff=np.abs(left.astype(float)-right.astype(float))
            finite=diff[np.isfinite(diff)]
            comparison.append(dict(field=key,shape=str(left.shape),max_abs_diff=float(finite.max()) if finite.size else 0.,
                                   exact_active=int(np.array_equal(left,right,equal_nan=True)),
                                   exact_repeat=int(np.array_equal(left,other,equal_nan=True))))
    with (a.output_dir/'state_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=comparison[0]);w.writeheader();w.writerows(comparison)
    print('outcomes',rows,flush=True)
    print('fields',len(comparison),'active exact',sum(x['exact_active'] for x in comparison),
          'repeat exact',sum(x['exact_repeat'] for x in comparison),flush=True)


if __name__=='__main__':main()

