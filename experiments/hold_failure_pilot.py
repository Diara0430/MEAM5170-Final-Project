"""Live hand-feedback pilot of post-contact scored wrist rotation."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch
import mujoco
from controllers import timing
from controllers.deadline_arm_filter import DeadlineArmFilter
from experiments import contact_preview, shape_catch
from experiments.hold_feasible_select import choose
from experiments.hold_ik_pilot import prepare
from experiments.hold_tilt_shadow import SnapshotRecorder
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene


def trial(model, seed, case, position, velocity, shape, policy):
    recorder=SnapshotRecorder(model)
    control={'plan':None,'attempted':0,'applied_steps':0,'selection_ms':None,'x':None,'y':None,'duration':None}
    original_run=contact_preview.run_case
    original_command=DeadlineArmFilter.command

    def command(self, data, plan, t):
        selected=control['plan']
        if policy=='active' and selected is not None and t>=selected.observation_time-1e-10:
            control['applied_steps']+=1
            plan=selected
        return original_command(self,data,plan,t)

    def wrap(*args, **kwargs):
        previous=kwargs['step_observer']
        def both(m,d,t,onset,close,old_velocity,reference):
            previous(m,d,t,onset,close,old_velocity,reference)
            step=round((t-onset)/m.opt.timestep)
            if control['plan'] is not None or step not in recorder.steps:
                return
            recorder.observe(m,d,t,onset,close,old_velocity,reference)
            ms,contacts,palm,speed,omega=recorder.snapshots[-1]
            if len({c[0] for c in contacts})<2 or speed>.05 or omega>1.:
                return
            control['attempted']+=1
            candidate,duration,_=choose(m,d,contacts,palm)
            if candidate is None:
                return
            _,plan,checks=prepare(m,d,candidate['palm_x_deg'],candidate['palm_y_deg'],duration)
            if checks['reason']!='ok':
                raise AssertionError('Selected plan became infeasible')
            control.update(plan=plan,selection_ms=ms,x=candidate['palm_x_deg'],
                           y=candidate['palm_y_deg'],duration=duration)
        kwargs['step_observer']=both
        return original_run(*args,**kwargs)

    with patch.object(contact_preview,'run_case',wrap),patch.object(DeadlineArmFilter,'command',command):
        row=shape_catch.simulate(model,seed,case,position,velocity,'normal','support',shape=shape,spins=(2.,5.,10.))
    return dict(seed=seed,case=case,shape=shape,policy=policy,
                accepted=row['accepted'],held=row['held'],qualified=row['qualified'],
                first_contact_s=row['first_contact_s'],drift_mm=row['drift_mm'],
                peak_speed=row['peak_speed'],peak_accel=row['peak_accel'],
                margin=row['joint_margin_rad'],force_fraction=row['force_fraction'],
                attempted=control['attempted'],selection_ms=control['selection_ms'],
                selected_x_deg=control['x'],selected_y_deg=control['y'],
                duration_s=control['duration'],applied_steps=control['applied_steps'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=2311)
    p.add_argument('--shapes',nargs='+',choices=['box','rock'],default=['box','rock'])
    p.add_argument('--cases',nargs='+',type=int,default=[0,1,4,7])
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();timing.set_mode('fixed');args.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for shape in args.shapes:
        model=build_scene(shape);center=capture_center(initial(model))
        for case,pos,vel,*_ in throws(center,model.opt.gravity,args.seed):
            if case not in args.cases:continue
            for policy in ('shadow','active','shadow_repeat'):
                result=trial(model,args.seed,case,pos,vel,shape,policy)
                rows.append(result);print(result,flush=True)
                with (args.output_dir/'trials.csv').open('w',newline='',encoding='utf-8') as f:
                    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()

