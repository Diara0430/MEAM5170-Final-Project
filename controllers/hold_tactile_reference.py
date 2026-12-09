"""Tactile-only upper-bound reference for friction-margin grasp regulation.

Reads simulated per-contact forces, points and normals: unavailable in the
project's blind realizable setting. This is feedback toward a target, not a
guarantee that the friction ratio will remain below it.
"""
import mujoco
import numpy as np
from controllers.lead_closure import LeadClosure


def normal_force_deficit(normal,tangent,friction,target_ratio=.7):
    if friction<=0 or not 0<target_ratio<1:raise ValueError('Invalid friction or target ratio')
    return max(0.,tangent/(friction*target_ratio)-max(0.,normal))


class HoldTactileReference(LeadClosure):
    def __init__(self,model,hand,*,upper_bound=False,hold_delay=.30,ramp_s=.08,
                 target_ratio=.7,max_extra_normal=1.,**kwargs):
        if not upper_bound:raise ValueError('This controller requires tactile upper-bound data')
        if hold_delay<0 or ramp_s<.05 or not 0<target_ratio<1 or max_extra_normal<=0:
            raise ValueError('Invalid tactile reference settings')
        super().__init__(model,hand,**kwargs)
        self.detected_at=None;self.hold_delay=hold_delay;self.ramp_s=ramp_s
        self.target_ratio=target_ratio;self.max_extra_normal=max_extra_normal
        self._tac_ids=np.asarray(hand.ids);self._tac_limits=np.asarray(hand.limits).copy()
        joints=model.actuator_trnid[self._tac_ids,0]
        self._tac_qadr=model.jnt_qposadr[joints];self._tac_dofs=model.jnt_dofadr[joints]
        self._tac_kp=model.actuator_gainprm[self._tac_ids,0].copy();self._tac_kd=-model.actuator_biasprm[self._tac_ids,2].copy()
        self._tac_torque=np.zeros(16);self._tac_jac=np.empty((3,model.nv));self._tac_wrench=np.empty(6)

    def contact_detected(self,now):
        if self.detected_at is None:self.detected_at=float(now)

    def observe(self,model,data,velocity=None):
        super().observe(model,data,velocity=velocity)
        best={}
        for i,c in enumerate(data.contact):
            if self.support.projectile not in (c.geom1,c.geom2) or c.efc_address<0:continue
            ball_second=c.geom2==self.support.projectile
            finger=c.geom1 if ball_second else c.geom2
            group=self.support.group.get(finger)
            if group is None or group not in range(4):continue
            mujoco.mj_contactForce(model,data,i,self._tac_wrench)
            normal=float(self._tac_wrench[0]);mu=float(c.friction[0])
            if normal<.1 or mu<=0:continue
            tangential=float(np.hypot(self._tac_wrench[1],self._tac_wrench[2]))
            deficit=min(self.max_extra_normal,normal_force_deficit(normal,tangential,mu,self.target_ratio))
            if deficit<=0:continue
            ratio=tangential/(mu*normal)
            if group in best and best[group][0]>=ratio:continue
            direction=c.frame[:3]*(1. if ball_second else -1.)
            mujoco.mj_jac(model,data,self._tac_jac,None,c.pos,model.geom_bodyid[finger])
            torque=deficit*(self._tac_jac[:,self._tac_dofs].T@direction)
            best[group]=(ratio,torque)
        self._tac_torque[:]=0.
        for _,torque in best.values():self._tac_torque+=torque

    def command(self,model,data,elapsed):
        super().command(model,data,elapsed)
        if self.detected_at is None:return
        u=float(np.clip((float(data.time)-self.detected_at-self.hold_delay)/self.ramp_s,0.,1.))
        blend=u*u*(3.-2.*u)
        if blend<=0:return
        q=data.qpos[self._tac_qadr];v=data.qvel[self._tac_dofs];target=data.ctrl[self._tac_ids]
        nominal=self._tac_kp*(target-q)-self._tac_kd*v
        # Do not add a torque that opposes the nominal joint torque. This avoids
        # deliberately reversing a commanded action; external motion can still open a finger.
        correction=np.where(nominal*self._tac_torque>=0.,self._tac_torque,0.)
        torque=nominal+blend*correction
        force_limits=model.actuator_forcerange[self._tac_ids]
        limited=model.actuator_forcelimited[self._tac_ids].astype(bool)
        # MuJoCo stores [0, 0] for *unlimited* actuators. Applying that
        # inactive range as a real limit would incorrectly zero their torque.
        torque[limited]=np.clip(torque[limited],force_limits[limited,0],force_limits[limited,1])
        data.ctrl[self._tac_ids]=np.clip(q+(torque+self._tac_kd*v)/self._tac_kp,self._tac_limits[:,0],self._tac_limits[:,1])
