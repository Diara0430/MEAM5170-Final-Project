"""Measure discrete object momentum and external contact/gravity impulses.

Requires a free body with its center of mass at its body origin. The post-step
callback must run before mj_forward or mj_kinematics refreshes data.xmat/contact.
Impulse residuals include integrator discretization and any omitted forces.
"""
import mujoco
import numpy as np


def rotation_from_quaternion(quaternion):
    result=np.empty(9);mujoco.mju_quat2Mat(result,np.asarray(quaternion,dtype=float))
    return result.reshape(3,3)


class ObjectImpulseAudit:
    def __init__(self,model,body_name='projectile',joint_name='flight'):
        self.body=model.body(body_name).id;self.joint=model.joint(joint_name).id
        if model.jnt_type[self.joint]!=mujoco.mjtJoint.mjJNT_FREE or model.jnt_bodyid[self.joint]!=self.body:
            raise ValueError('Expected a free-joint object')
        if np.linalg.norm(model.body_ipos[self.body])>1e-10:
            raise ValueError('Object COM must coincide with its body origin')
        self.qadr=int(model.jnt_qposadr[self.joint]);self.vadr=int(model.jnt_dofadr[self.joint])
        self.mass=float(model.body_mass[self.body]);self.inertia=model.body_inertia[self.body].copy()
        self.inertia_rotation=rotation_from_quaternion(model.body_iquat[self.body])
        if self.mass<=0 or np.any(self.inertia<=0):raise ValueError('Positive mass and inertia required')
        self.rows=[]

    def record(self,model,data,t,onset,previous_velocity):
        dt=float(model.opt.timestep);pre=previous_velocity[self.vadr:self.vadr+6];post=data.qvel[self.vadr:self.vadr+6]
        # mj_step 后、刷新运动学前的 xmat 和接触属于步初；qpos/qvel 属于步末。
        before=data.body(self.body).xmat.reshape(3,3).copy()
        after=rotation_from_quaternion(data.qpos[self.qadr+3:self.qadr+7])
        ri=self.inertia_rotation;I_body=ri@np.diag(self.inertia)@ri.T
        angular_before=before@I_body@pre[3:];angular_after=after@I_body@post[3:]
        delta_p=self.mass*(post[:3]-pre[:3]);delta_h=angular_after-angular_before
        force=np.zeros(3);torque=np.zeros(3);hand_force=np.zeros(3);floor_force=np.zeros(3)
        wrench=np.empty(6);count=loaded_count=0;normal_sum=0.;center=data.body(self.body).xipos.copy()
        for i,c in enumerate(data.contact):
            b1=int(model.geom_bodyid[c.geom1]);b2=int(model.geom_bodyid[c.geom2])
            if (b1==self.body)==(b2==self.body) or c.efc_address<0:continue
            mujoco.mj_contactForce(model,data,i,wrench)
            normal=max(0.,float(wrench[0]));normal_sum+=normal;loaded_count+=int(normal>=.02)
            sign=1. if b2==self.body else -1.;basis=sign*c.frame.reshape(3,3).T
            f=basis@wrench[:3];tau=np.cross(c.pos-center,f)+basis@wrench[3:]
            force+=f;torque+=tau;count+=1
            other=c.geom1 if b2==self.body else c.geom2
            name=model.body(int(model.geom_bodyid[other])).name or ''
            if name.startswith('hand/'):hand_force+=f
            if other==model.geom('floor').id:floor_force+=f
        external=data.xfrc_applied[self.body].copy()
        gravity=self.mass*np.asarray(model.opt.gravity)
        predicted_p=dt*(force+gravity+external[:3]);predicted_h=dt*(torque+external[3:])
        residual_p=delta_p-predicted_p;residual_h=delta_h-predicted_h
        # 单独检查，避免未计输入恰好相互抵消后被误判为零。
        sl=slice(self.vadr,self.vadr+6)
        unmodeled=max(float(np.linalg.norm(data.qfrc_applied[sl])),float(np.linalg.norm(data.qfrc_passive[sl])),
                      float(np.linalg.norm(data.qfrc_actuator[sl])))
        # 两种表达由同一个约束求解器产生，仅作为坐标转换/力符号的一致性检查。
        constraint=data.qfrc_constraint[self.vadr:self.vadr+6]
        constraint_force_error=force-constraint[:3]
        constraint_torque_error=before.T@torque-constraint[3:]
        row=dict(ms=round(1000.*(t-onset),6),time_start_s=float(t),dt_s=dt,contact_count=count,
                 loaded_contact_count=loaded_count,normal_load_sum_N=normal_sum,
                 object_mass_kg=self.mass,
                 contact_force_N=float(np.linalg.norm(force)),hand_force_N=float(np.linalg.norm(hand_force)),
                 floor_force_N=float(np.linalg.norm(floor_force)),contact_torque_Nm=float(np.linalg.norm(torque)),
                 delta_p_Ns=float(np.linalg.norm(delta_p)),delta_h_Nms=float(np.linalg.norm(delta_h)),
                 gravity_impulse_Ns=float(np.linalg.norm(gravity*dt)),
                 linear_residual_Ns=float(np.linalg.norm(residual_p)),angular_residual_Nms=float(np.linalg.norm(residual_h)),
                 contact_vs_constraint_force_N=float(np.linalg.norm(constraint_force_error)),
                 contact_vs_constraint_torque_Nm=float(np.linalg.norm(constraint_torque_error)),
                 unmodeled_generalized_force_norm=unmodeled,
                 angular_speed_before_rad_s=float(np.linalg.norm(pre[3:])),angular_speed_after_rad_s=float(np.linalg.norm(post[3:])))
        for label,vec in [('gravity_force',gravity),('external_f',external[:3]),('external_tau',external[3:]),
                          ('delta_p',delta_p),('delta_h',delta_h),('contact_f',force),('contact_tau',torque),
                          ('predicted_p',predicted_p),('predicted_h',predicted_h),('residual_p',residual_p),('residual_h',residual_h)]:
            for axis,value in zip('xyz',vec):row[label+'_'+axis]=float(value)
        self.rows.append(row)
