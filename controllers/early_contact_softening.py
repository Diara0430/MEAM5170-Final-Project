"""Contact-triggered proximal torque-reference softening for the cuboid study."""
import numpy as np
from controllers.proximal_cushion import ProximalCushionClosure


class EarlyContactSoftening(ProximalCushionClosure):
    def __init__(self,model,hand,*,scale=1.,shadow=False,torque_cap=.35):
        if scale!=1.:raise ValueError('This experiment preserves the nominal finger goals')
        if not np.isfinite(torque_cap) or torque_cap<=0:raise ValueError('Positive torque cap required')
        super().__init__(model,hand,scale=1.)
        self.shadow=bool(shadow);self.cap=float(torque_cap);self.dt=model.opt.timestep
        self.joints=(5,9);self.groups=(1,2)
        self.actuator=np.array([hand.ids[i] for i in self.joints])
        self.prox_qadr=np.array([model.joint(f'hand/{i}').qposadr[0] for i in self.joints])
        self.prox_dofs=np.array([model.joint(f'hand/{i}').dofadr[0] for i in self.joints])
        self.prox_kp=model.actuator_gainprm[self.actuator,0].copy()
        self.prox_kd=-model.actuator_biasprm[self.actuator,2].copy()
        if np.any(self.prox_kp<=0):raise ValueError('Positive position-actuator gain required')
        self.mix=np.zeros(2);self.gated_steps=0;self.applied_steps=0
        self.full_steps=0;self.max_requested_reduction=0.

    def command(self,model,data,elapsed):
        # 先执行原来的闭指；只用上一个完成物理步检测到的承载指，且只干预前 180 ms。
        super().command(model,data,elapsed)
        gate=np.array([elapsed<=.180 and group in self.support.loaded for group in self.groups])
        target=gate.astype(float)
        # 10 ms 内进入，40 ms 内退出；离开接触后可能有短暂的恢复过渡。
        rate=np.where(target>self.mix,self.dt/.010,self.dt/.040)
        self.mix+=np.clip(target-self.mix,-rate,rate)
        q=data.qpos[self.prox_qadr];v=data.qvel[self.prox_dofs]
        original=data.ctrl[self.actuator].copy()
        nominal=self.prox_kp*(original-q)-self.prox_kd*v
        limited=np.minimum(nominal,self.cap)
        softened=nominal+self.mix*(limited-nominal)
        command=np.clip(q+(softened+self.prox_kd*v)/self.prox_kp,
                        self.hand.limits[list(self.joints),0],self.hand.limits[list(self.joints),1])
        difference=self.prox_kp*(original-command)
        self.gated_steps+=int(np.any(gate));self.full_steps+=int(np.any(self.mix>=1.-1e-9))
        self.max_requested_reduction=max(self.max_requested_reduction,float(np.max(difference)))
        if not self.shadow:
            data.ctrl[self.actuator]=command
            self.applied_steps+=int(np.max(np.abs(difference))>1e-9)

    def diagnostics(self):
        return dict(softening_gated_steps=self.gated_steps,softening_full_steps=self.full_steps,
                    softening_applied_steps=self.applied_steps,
                    softening_max_requested_reduction_Nm=self.max_requested_reduction,
                    softening_cap_Nm=self.cap,softening_shadow=int(self.shadow))
