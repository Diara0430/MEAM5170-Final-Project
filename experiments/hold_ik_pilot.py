"""Paired hold-state IK pilot for palm-frame tilt candidates."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from controllers import timing
from controllers.arm_reference_tracker import ArmReferenceTracker
from controllers.intercept_planner import InterceptPlanner, InterceptPlan
from controllers.contact_closure import ContactClosure
from controllers.hand import LeapHand
from experiments import contact_preview, shape_catch
from experiments.hold_tilt_shadow import SnapshotRecorder, candidate_scores, MIN_GAIN
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene


def prepare(model, snapshot, x_deg, y_deg, duration=.8):
    data=mujoco.MjData(model)
    mujoco.mj_copyData(data,model,snapshot)
    mujoco.mj_forward(model,data)
    planner=InterceptPlanner(model,data)
    palm=data.body(planner.palm)
    rotation=palm.xmat.reshape(3,3).copy() @ Rotation.from_euler('xy',[x_deg,y_deg],degrees=True).as_matrix()
    # 固定掌心原点，只改变掌面朝向。
    point=palm.xpos.copy()+rotation@planner.local_capture
    q_goal, ep, er=planner.solve_pose(point,rotation)
    if q_goal is None:
        return data,None,dict(reason='ik_failed',position_error_mm=1000*ep,orientation_error_deg=np.degrees(er))
    coefs, vmax, amax, margin=planner.trajectory(q_goal,duration)
    collision=planner.path_collision(coefs)
    reason='ok'
    if margin<0:reason='joint_limit'
    elif vmax>1.:reason='reference_speed'
    elif amax>4.:reason='reference_acceleration'
    elif collision:reason='sampled_collision'
    plan=InterceptPlan(float(data.time),float(data.time)+duration,point,rotation,q_goal,coefs)
    return data,plan,dict(reason=reason,position_error_mm=1000*ep,orientation_error_deg=np.degrees(er),
                          planned_speed=vmax,planned_acceleration=amax,joint_margin=margin,collision=int(collision))


def run(model, snapshot, x_deg, y_deg, duration=.8):
    data,plan,checks=prepare(model,snapshot,x_deg,y_deg,duration)
    if checks['reason']!='ok':return checks
    tracker=ArmReferenceTracker(model)
    mapping=ContactClosure(model,LeapHand(model))
    obj=model.body('projectile').id
    palm=model.body('hand/palm_lower').id
    floor=model.geom('floor').id
    projectile=model.geom('projectile').id
    hand_ctrl=data.ctrl.copy()
    def relative():
        p=data.body(palm)
        return p.xmat.reshape(3,3).T@(data.body(obj).xpos-p.xpos)
    baseline=relative()
    dt=model.opt.timestep
    previous=data.qvel[tracker.dofs].copy()
    max_v=max_a=max_drift=0.
    floor_hit=False;missing=0
    for i in range(round((duration+.4)/dt)):
        data.ctrl[:]=hand_ctrl
        tracker.command(data,plan,float(data.time))
        mujoco.mj_step(model,data)
        velocity=data.qvel[tracker.dofs].copy()
        max_v=max(max_v,float(np.max(np.abs(velocity))))
        max_a=max(max_a,float(np.max(np.abs(velocity-previous)))/dt)
        previous=velocity
        touching=set()
        for contact in data.contact:
            if projectile in (contact.geom1,contact.geom2):
                touching.add(contact.geom2 if contact.geom1==projectile else contact.geom1)
        floor_hit |= floor in touching
        missing+=int(not any(g in mapping.group and mapping.group[g]>=0 for g in touching))
        mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
        max_drift=max(max_drift,1000*float(np.linalg.norm(relative()-baseline)))
    current=data.body(palm).xmat.reshape(3,3)
    error=np.degrees(np.arccos(np.clip((np.trace(plan.palm_rotation.T@current)-1)/2,-1,1)))
    checks.update(max_drift_mm=max_drift,floor=int(floor_hit),missing_steps=missing,
                  peak_speed=max_v,peak_acceleration=max_a,final_orientation_error_deg=error,
                  tracker_clipped_steps=tracker.clipped_steps)
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=2311)
    p.add_argument('--shape',choices=['box','cylinder','ellipsoid','rock'],default='box')
    p.add_argument('--cases',nargs='+',type=int,default=[0,1,4,7])
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();timing.set_mode('fixed');a.output_dir.mkdir(parents=True,exist_ok=True)
    m=build_scene(a.shape);center=capture_center(initial(m));rows=[]
    for case,pos,vel,*_ in throws(center,m.opt.gravity,a.seed):
        if case not in a.cases:continue
        holder=[];recorder=SnapshotRecorder(m);original=contact_preview.run_case
        def wrapped(*args,**kwargs):
            observer=kwargs['step_observer']
            def both(model,data,t,onset,close,velocity,reference):
                observer(model,data,t,onset,close,velocity,reference)
                if abs(t-onset-.6)<model.opt.timestep/4:
                    recorder.observe(model,data,t,onset,close,velocity,reference)
                    clone=mujoco.MjData(model);mujoco.mj_copyData(clone,model,data);holder.append(clone)
            kwargs['step_observer']=both
            return original(*args,**kwargs)
        with patch.object(contact_preview,'run_case',wrapped):
            outcome=shape_catch.simulate(m,a.seed,case,pos,vel,'normal','support',shape=a.shape)
        if not holder or not recorder.snapshots:
            rows.append(dict(case=case,policy='capture',reason='no_snapshot',original_held=outcome['held']))
            continue
        _,contacts,palm,speed,omega=recorder.snapshots[0]
        ready=bool(outcome['accepted'] and len({c[0] for c in contacts})>=2 and speed<=.05 and omega<=1.)
        scored=None
        if ready:
            candidates=list(candidate_scores(contacts,palm,m.opt.gravity,m.body_mass[m.body('projectile').id],
                                             m.geom_rbound[m.geom('projectile').id]))
            best=max(candidates,key=lambda c:c['load_factor_half_mu'])
            if best['load_factor_half_mu']>=1. and best['load_factor_half_mu']-candidates[0]['load_factor_half_mu']>=MIN_GAIN:
                scored=(best['palm_x_deg'],best['palm_y_deg'])
        options=[('hold',0.,0.),('fixed',0.,10.)]
        if scored is not None:options.append(('scored',*scored))
        else:rows.append(dict(case=case,policy='scored',reason='not_selected',original_held=outcome['held']))
        for policy,x,y in options:
            result=run(m,holder[0],x,y)
            row=dict(case=case,policy=policy,x_deg=x,y_deg=y,original_held=outcome['held'],**result)
            rows.append(row);print(row,flush=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (a.output_dir/'trials.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


if __name__=='__main__':main()

