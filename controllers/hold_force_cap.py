"""Opt-in known-model finger-torque cap; no per-contact sensing.

This uses fingertip Jacobian column norms as conservative moment-arm bounds.
It is a torque limit, not a proof that the actual contact forces can support an
unknown geometry or that force closure holds.
"""
import mujoco
import numpy as np

from controllers.lead_closure import LeadClosure


def gravity_force_bound(mass, gravity, friction, safety, acceleration):
    values=np.asarray([mass,gravity,friction,safety,acceleration],dtype=float)
    if not np.isfinite(values).all() or mass<=0 or gravity<=0 or friction<=0 or safety<1 or acceleration<0:
        raise ValueError('Invalid known-model force-bound parameters')
    return safety*mass*(gravity+acceleration)/friction


class HoldForceCapClosure(LeadClosure):
    """Ramp toward a Jacobian-based torque cap after detected contact."""
    TIP_NAMES=('hand/fingertip','hand/fingertip_2','hand/fingertip_3','hand/thumb_fingertip')

    def __init__(self,model,hand,*,hold_delay=.30,ramp_s=.08,friction=.8,safety=2.,acceleration=1.,**kwargs):
        super().__init__(model,hand,**kwargs)
        if hold_delay<0 or ramp_s<.05:raise ValueError('Invalid hold delay or ramp')
        self.detected_at=None;self.hold_delay=hold_delay;self.ramp_s=ramp_s
        self.force_bound=gravity_force_bound(float(model.body('projectile').mass[0]),
            float(np.linalg.norm(model.opt.gravity)),friction,safety,acceleration)
        self._cap_ids=np.asarray(hand.ids);self._cap_limits=np.asarray(hand.limits).copy()
        joints=model.actuator_trnid[self._cap_ids,0]
        self._cap_qadr=model.jnt_qposadr[joints];self._cap_dofs=model.jnt_dofadr[joints]
        self._cap_kp=model.actuator_gainprm[self._cap_ids,0].copy();self._cap_kd=-model.actuator_biasprm[self._cap_ids,2].copy()
        if np.any(self._cap_kp<=0):raise ValueError('Positive actuator gains required')
        self.tips=[model.body(name).id for name in self.TIP_NAMES]
        self._cap_jac=np.empty((3,model.nv))

    def contact_detected(self,now):
        if self.detected_at is None:self.detected_at=float(now)

    def command(self,model,data,elapsed):
        super().command(model,data,elapsed)
        if self.detected_at is None:return
        u=float(np.clip((float(data.time)-self.detected_at-self.hold_delay)/self.ramp_s,0.,1.))
        blend=u*u*(3.-2.*u)
        if blend<=0:return
        caps=np.zeros(16)
        for finger,body in enumerate(self.tips):
            mujoco.mj_jac(model,data,self._cap_jac,None,data.body(body).xpos,body)
            section=slice(4*finger,4*finger+4)
            caps[section]=self.force_bound*np.linalg.norm(self._cap_jac[:,self._cap_dofs[section]],axis=0)
        q=data.qpos[self._cap_qadr];v=data.qvel[self._cap_dofs];target=data.ctrl[self._cap_ids].copy()
        torque=self._cap_kp*(target-q)-self._cap_kd*v
        adjusted=(1.-blend)*torque+blend*np.clip(torque,-caps,caps)
        data.ctrl[self._cap_ids]=np.clip(q+(adjusted+self._cap_kd*v)/self._cap_kp,self._cap_limits[:,0],self._cap_limits[:,1])
