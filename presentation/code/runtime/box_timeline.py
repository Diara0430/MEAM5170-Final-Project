"""Read-only MuJoCo contact and joint timeline for presentation box trials."""
import csv
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from controllers.contact_closure import ContactClosure
from controllers.hand import LeapHand

class BoxTimeline:
    def __init__(self, model, seed, case, out):
        self.model=model;self.seed=seed;self.case=case;self.out=Path(out)
        self.map=ContactClosure(model,LeapHand(model))
        self.dofs=[int(model.joint(f'joint{i}').dofadr[0]) for i in range(1,8)]
        self.finger_q=[]
        for i in range(16):
            act=model.actuator(f'hand/{i}').id
            joint=int(model.actuator_trnid[act,0]);self.finger_q.append(int(model.jnt_qposadr[joint]))
        self.rows=[];self.motion=[];self.previous=None;self.rotation_at_contact=None
        self.object_body=model.body("projectile").id

    def record(self, model, data, info):
        t=float(data.time);onset=info['first_contact_s'];velocity=data.qvel[self.dofs].copy()
        accel=np.zeros(7);valid=False
        if self.previous is not None and t>self.previous[0]+1e-12:
            accel=(velocity-self.previous[1])/(t-self.previous[0]);valid=True
        self.previous=(t,velocity)
        palm=data.body('hand/palm_lower');obj=data.body('projectile')
        rotation=palm.xmat.reshape(3,3).T@obj.xmat.reshape(3,3)
        rel=palm.xmat.reshape(3,3).T@(obj.xpos-palm.xpos)
        if onset is not None and self.rotation_at_contact is None:self.rotation_at_contact=rotation.copy()
        angle=None if self.rotation_at_contact is None else float(np.degrees(Rotation.from_matrix(self.rotation_at_contact.T@rotation).magnitude()))
        normal=0.;tangent=0.;max_ratio=None;loaded=0;force=np.zeros(6)
        for i,c in enumerate(data.contact):
            if self.map.projectile not in (c.geom1,c.geom2) or c.efc_address<0:continue
            other=c.geom2 if c.geom1==self.map.projectile else c.geom1
            if other not in self.map.group:continue
            mujoco.mj_contactForce(model,data,i,force)
            n=max(0.,float(force[0]));ft=float(np.linalg.norm(force[1:3]))
            normal+=n;tangent+=ft
            if n>=.1 and c.friction[0]>1e-9:
                ratio=ft/(float(c.friction[0])*n);max_ratio=ratio if max_ratio is None else max(max_ratio,ratio)
            loaded+=1
        row=dict(time_s=t,time_from_contact_s=None if onset is None else t-onset,
                 contact_s=onset,close_s=info.get('close_s'),floor=int(bool(info['floor'])),
                 finger_contact=int(bool(info['finger_contact'])),drift_mm=float(info['drift_mm']),
                 rel_x_mm=float(rel[0]*1000),rel_y_mm=float(rel[1]*1000),rel_z_mm=float(rel[2]*1000),
                 rotation_from_contact_deg=angle,normal_N=normal,tangential_N=tangent,
                 max_contact_friction_ratio=max_ratio,hand_object_contacts=loaded,
                 acceleration_valid=int(valid),max_abs_arm_accel_rad_s2=float(np.max(np.abs(accel))) if valid else None)
        row.update({f'arm_accel_{i+1}_rad_s2':float(v) if valid else None for i,v in enumerate(accel)})
        row.update({f'finger_joint_{i}_rad':float(data.qpos[j]) for i,j in enumerate(self.finger_q)})
        self.rows.append(row)

    def record_motion(self, model, data, t, onset, close, previous_velocity, reference):
        """Sample contacts every 10 ms using pre-step velocities and contact Jacobians.

        The callback is after mj_step but before kinematics are refreshed, matching
        the existing contact_tangential_audit step-observer convention.
        """
        if round((t-onset)/model.opt.timestep) % 5:
            return
        force=np.empty(6); jo=np.empty((3,model.nv)); jh=np.empty((3,model.nv))
        obj=data.body('projectile')
        for i,c in enumerate(data.contact):
            if self.map.projectile not in (c.geom1,c.geom2) or c.efc_address<0:
                continue
            other=c.geom2 if c.geom1==self.map.projectile else c.geom1
            group=self.map.group.get(other)
            if group is None:
                continue
            mujoco.mj_contactForce(model,data,i,force)
            normal=max(0.,float(force[0]))
            if normal<.1:
                continue
            mujoco.mj_jac(model,data,jo,None,c.pos,self.object_body)
            mujoco.mj_jac(model,data,jh,None,c.pos,model.geom_bodyid[other])
            relative=(jo-jh)@previous_velocity
            n=np.asarray(c.frame[:3],dtype=float)
            tangent=relative-n*(relative@n)
            local=obj.xmat.reshape(3,3).T@(c.pos-obj.xpos)
            ft=float(np.linalg.norm(force[1:3]));mu=float(c.friction[0])
            self.motion.append(dict(step_time_s=float(t),frame_time_s=float(t+model.opt.timestep),
                time_from_contact_s=float(t-onset),group=int(group),geom=int(other),
                geom_name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(other)) or '',
                contact_index=i,normal_N=normal,tangent_force_N=ft,mu=mu,
                friction_ratio=None if mu<=1e-9 else ft/(mu*normal),
                tangent_speed_m_s=float(np.linalg.norm(tangent)),
                object_contact_x_mm=float(local[0]*1000),object_contact_y_mm=float(local[1]*1000),
                object_contact_z_mm=float(local[2]*1000)))

    def save(self):
        self.out.mkdir(parents=True,exist_ok=True)
        path=self.out/f'box_{self.seed}_case{self.case}_trace.csv'
        with path.open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=self.rows[0]);w.writeheader();w.writerows(self.rows)
        motion_path=self.out/f'box_{self.seed}_case{self.case}_contact_motion.csv'
        fields=('step_time_s','frame_time_s','time_from_contact_s','group','geom','geom_name',
                'contact_index','normal_N','tangent_force_N','mu','friction_ratio','tangent_speed_m_s',
                'object_contact_x_mm','object_contact_y_mm','object_contact_z_mm')
        with motion_path.open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(self.motion)
