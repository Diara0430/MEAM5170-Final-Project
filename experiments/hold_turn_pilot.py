"""Branch the same caught state to compare bounded joint-6 turns."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from controllers import timing
from controllers.contact_closure import ContactClosure
from controllers.hand import LeapHand
from experiments import contact_preview, shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u*u*u*(10. + u*(-15. + 6.*u))


def run_branch(model, snapshot, angle_deg):
    d = mujoco.MjData(model)
    mujoco.mj_copyData(d, model, snapshot)
    mujoco.mj_forward(model, d)
    obj = model.body('projectile').id
    palm = model.body('hand/palm_lower').id
    floor = model.geom('floor').id
    projectile = model.geom('projectile').id
    mapping = ContactClosure(model, LeapHand(model))
    joint = model.joint('joint6')
    actuator = model.actuator('act6').id
    dof = joint.dofadr[0]
    initial_ctrl = d.ctrl.copy()
    # 从已下发的执行器目标连续出发，避免在分支首步引入控制跳变。
    origin = float(initial_ctrl[actuator])
    initial_q = float(d.qpos[joint.qposadr[0]])
    target = origin + np.deg2rad(angle_deg)
    lower, upper = model.jnt_range[joint.id]
    ctrl_lo, ctrl_hi = model.actuator_ctrlrange[actuator]
    if not (lower <= target <= upper and ctrl_lo <= target <= ctrl_hi):
        return dict(angle_deg=angle_deg, eligible=0)
    def relative():
        p=d.body(palm)
        return p.xmat.reshape(3,3).T @ (d.body(obj).xpos-p.xpos)
    reference = relative()
    dt=model.opt.timestep
    max_drift=max_speed=max_accel=max_force=0.
    max_accel_after_20ms=0.
    arm_dofs=[model.joint(f'joint{i}').dofadr[0] for i in range(1,8)]
    arm_previous=d.qvel[arm_dofs].copy()
    max_arm_speed=max_arm_accel=0.
    floor_hit=False; missing=0
    previous=float(d.qvel[dof])
    for i in range(round(1.2/dt)):
        d.ctrl[:] = initial_ctrl
        d.ctrl[actuator] = origin + (target-origin)*smooth(i*dt/.8)
        mujoco.mj_step(model,d)
        arm_velocity=d.qvel[arm_dofs].copy()
        max_arm_speed=max(max_arm_speed,float(np.max(np.abs(arm_velocity))))
        max_arm_accel=max(max_arm_accel,float(np.max(np.abs(arm_velocity-arm_previous)))/dt)
        arm_previous=arm_velocity
        speed=float(d.qvel[dof])
        max_speed=max(max_speed,abs(speed))
        max_accel=max(max_accel,abs(speed-previous)/dt)
        if i*dt>=.02:
            max_accel_after_20ms=max(max_accel_after_20ms,abs(speed-previous)/dt)
        previous=speed
        max_force=max(max_force,abs(float(d.actuator_force[actuator])))
        touching=set()
        for contact in d.contact:
            if projectile in (contact.geom1,contact.geom2):
                touching.add(contact.geom2 if contact.geom1==projectile else contact.geom1)
        floor_hit |= floor in touching
        missing += int(not any(g in mapping.group and mapping.group[g]>=0 for g in touching))
        mujoco.mj_kinematics(model,d)
        mujoco.mj_comPos(model,d)
        max_drift=max(max_drift,1000.*float(np.linalg.norm(relative()-reference)))
    actual=float(d.qpos[joint.qposadr[0]])
    return dict(angle_deg=angle_deg,eligible=1,max_drift_mm=max_drift,
                floor=int(floor_hit),missing_finger_steps=missing,
                joint6_peak_speed_rad_s=max_speed,joint6_peak_accel_rad_s2=max_accel,
                joint6_peak_force=max_force,joint6_peak_accel_after20_rad_s2=max_accel_after_20ms,
                arm_peak_speed_rad_s=max_arm_speed,arm_peak_accel_rad_s2=max_arm_accel,
                actual_angle_deg=np.rad2deg(actual-initial_q),
                target_error_deg=np.rad2deg(actual-target))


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
        holder=[];original=contact_preview.run_case
        def wrapped(*args,**kwargs):
            observe=kwargs['step_observer']
            def both(model,data,t,onset,close,velocity,ref):
                observe(model,data,t,onset,close,velocity,ref)
                if abs(t-onset-.6)<model.opt.timestep/4:
                    copy=mujoco.MjData(model);mujoco.mj_copyData(copy,model,data)
                    holder.append(copy)
            kwargs['step_observer']=both
            return original(*args,**kwargs)
        with patch.object(contact_preview,'run_case',wrapped):
            result=shape_catch.simulate(m,a.seed,case,pos,vel,'normal','support',shape=a.shape)
        if not holder:
            rows.append(dict(seed=a.seed,shape=a.shape,case=case,captured=0,catch_held=result['held'],angle_deg=None,eligible=0))
            continue
        for angle in (0,-10,10):
            row=dict(seed=a.seed,shape=a.shape,case=case,captured=1,catch_held=result['held'])
            row.update(run_branch(m,holder[0],angle))
            rows.append(row)
            print(a.shape,case,angle,row,flush=True)
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (a.output_dir/'trials.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
