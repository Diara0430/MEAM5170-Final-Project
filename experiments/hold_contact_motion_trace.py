"""Record simulated contact-point motion and object rotation during wrist adjustment."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.contact_tangential_audit import ContactMotionAudit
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
    frames=[]
    motion=ContactMotionAudit(model)
    points=[]
    rotation_reference=[None]
    def record_frame(m,d,info,observer,tracker):
        onset=info['first_contact_s']
        if onset is None:return
        force=np.empty(6);loads={g:0. for g in (-1,0,1,2,3)}
        for i,c in enumerate(d.contact):
            if recorder.mapping.projectile not in (c.geom1,c.geom2) or c.efc_address<0:continue
            other=c.geom2 if c.geom1==recorder.mapping.projectile else c.geom1
            group=recorder.mapping.group.get(other)
            if group is None:continue
            mujoco.mj_contactForce(m,d,i,force);loads[group]+=max(0.,float(force[0]))
        palm=d.body('hand/palm_lower');obj=d.body('projectile')
        palm_R=palm.xmat.reshape(3,3)
        rel=palm_R.T@(obj.xpos-palm.xpos)
        relative_R=palm_R.T@obj.xmat.reshape(3,3)
        if float(d.time)-onset>=.3-1e-10 and rotation_reference[0] is None:
            rotation_reference[0]=relative_R.copy()
        rot=None if rotation_reference[0] is None else np.degrees(Rotation.from_matrix(rotation_reference[0].T@relative_R).magnitude())
        frames.append(dict(rotation_deg=rot,ms=round(1000*(float(d.time)-onset),5),finger=int(info['finger_contact']),
            floor=int(info['floor']),drift_mm=info['drift_mm'],x_mm=1000*rel[0],y_mm=1000*rel[1],z_mm=1000*rel[2],
            palm_N=loads[-1],index_N=loads[0],middle_N=loads[1],ring_N=loads[2],thumb_N=loads[3]))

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
            if step%5==0:
                motion.observe(m,d,t,onset,close,old_velocity,reference)
                force=np.empty(6)
                obj=d.body('projectile')
                for i,c in enumerate(d.contact):
                    if recorder.mapping.projectile not in (c.geom1,c.geom2) or c.efc_address<0:continue
                    other=c.geom2 if c.geom1==recorder.mapping.projectile else c.geom1
                    group=recorder.mapping.group.get(other)
                    if group is None:continue
                    mujoco.mj_contactForce(m,d,i,force)
                    if force[0]<.02:continue
                    local=obj.xmat.reshape(3,3).T@(c.pos-obj.xpos)
                    points.append(dict(ms=round(1000*(t-onset),5),group=group,geom=int(other),
                        normal_N=float(force[0]),obj_x_mm=1000*local[0],obj_y_mm=1000*local[1],obj_z_mm=1000*local[2]))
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
        row=shape_catch.simulate(model,seed,case,position,velocity,'normal','support',shape=shape,spins=(2.,5.,10.),record_frame=record_frame)
    for suffix,items in (('motion',motion.rows),('points',points)):
        if items:
            with (TRACE_ROOT / f'{shape}_{case}_{policy}_{suffix}.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=items[0]);writer.writeheader();writer.writerows(items)
    if frames:
        path=TRACE_ROOT / f'{shape}_{case}_{policy}_frames.csv'
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=frames[0]);writer.writeheader();writer.writerows(frames)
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
    global TRACE_ROOT
    TRACE_ROOT=args.output_dir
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

