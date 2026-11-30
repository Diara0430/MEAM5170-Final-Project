"""Experimental bounded per-digit closure-phase feedback; not a default policy."""
import numpy as np
from controllers.proximal_cushion import ProximalCushionClosure


class ContactPhaseClosure(ProximalCushionClosure):
    """Delay loaded middle/ring proximal references before stable opposition.

    Completed-step contact states come from the inherited simulated support sensor.
    The control is experimental and not a force, speed, or hardware safety limit.
    """
    def __init__(self,model,hand,*,scale=1.,shadow=False):
        if scale!=1.:raise ValueError('This experiment keeps nominal target angles')
        super().__init__(model,hand,scale=scale)
        self.shadow=bool(shadow);self.last_elapsed=None
        self.phase=np.zeros(2);self.rate=np.ones(2);self.spent=np.zeros(2,dtype=bool)
        self.gated_steps=0;self.modified_steps=0;self.max_delay=np.zeros(2)

    def adjust_shape_reference(self,elapsed):
        elapsed=float(elapsed)
        if self.last_elapsed is None:
            self.phase[:]=elapsed;self.last_elapsed=elapsed
            return
        dt=elapsed-self.last_elapsed
        if dt < -1e-10:raise ValueError('Closure time moved backwards')
        if dt <= 1e-12:return
        # 接近延迟上限时预先恢复相位速度，避免撞到上限才突然变速。
        remaining=.040-(self.last_elapsed-self.phase)
        recovery_budget=(1.-self.rate)**2*.040+dt
        self.spent|=(remaining<=recovery_budget)
        # 相应指已经承载且未达到稳定对向支撑时才降速；累计延迟最多40 ms。
        gate=np.array([elapsed<=.180 and group in self.support.loaded and not self.support.holding
                       and not self.spent[i] for i,group in enumerate((1,2))])
        target=np.where(gate,.5,1.);old_rate=self.rate.copy()
        # 平滑调整相位速度：10 ms 进入、40 ms 退出，防止参考位置突跳。
        change=np.where(target<self.rate,.5*dt/.010,.5*dt/.040)
        self.rate+=np.clip(target-self.rate,-change,change)
        previous=self.phase.copy();self.phase+=self.rate*dt
        minimum=np.maximum(0.,elapsed-.040)
        reached=self.phase<=minimum+1e-12
        self.phase=np.maximum(self.phase,minimum);self.phase=np.minimum(self.phase,elapsed)
        self.spent|=reached
        # 达到延迟上限时，使用真实相位增量恢复速度，保持位移连续。
        effective=(self.phase-previous)/dt
        acceleration=(effective-old_rate)/dt
        self.rate=effective;self.max_delay=np.maximum(self.max_delay,elapsed-self.phase)
        self.gated_steps+=int(np.any(gate))
        if not self.shadow:
            old=np.r_[self.shape[[5,9]],self.shape_velocity[[5,9]],self.shape_acceleration[[5,9]]].copy()
            duration=self.config.unloaded_duration
            for i,j in enumerate((5,9)):
                s=float(np.clip(self.phase[i]/duration,0.,1.));delta=self.hand.closed[j]-self.hand.open_pose[j]
                base_v=delta*6.*s*(1.-s)/duration
                base_a=delta*6.*(1.-2.*s)/duration**2 if s<1. else 0.
                self.shape[j]=self.hand.open_pose[j]+delta*s*s*(3.-2.*s)
                self.shape_velocity[j]=base_v*effective[i]
                self.shape_acceleration[j]=base_a*effective[i]**2+base_v*acceleration[i]
            new=np.r_[self.shape[[5,9]],self.shape_velocity[[5,9]],self.shape_acceleration[[5,9]]]
            self.modified_steps+=int(np.max(np.abs(new-old))>1e-10)
        self.last_elapsed=elapsed

    def diagnostics(self):
        return dict(phase_shadow=int(self.shadow),phase_gated_steps=self.gated_steps,
                    phase_modified_steps=self.modified_steps,
                    middle_max_delay_ms=1000.*float(self.max_delay[0]),
                    ring_max_delay_ms=1000.*float(self.max_delay[1]),
                    middle_delay_exhausted=int(self.spent[0]),ring_delay_exhausted=int(self.spent[1]))
