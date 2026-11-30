"""Experimental independent near-palm reference timing; not a default policy."""
from dataclasses import replace
import numpy as np
from controllers.proximal_cushion import ProximalCushionClosure


class ProximalSpeedClosure(ProximalCushionClosure):
    def __init__(self,model,hand,*,scale=1.,duration_multiplier=1.):
        if not np.isfinite(duration_multiplier) or not 1. <= duration_multiplier <= 3.:
            raise ValueError('Duration multiplier must be between 1 and 3')
        super().__init__(model,hand,scale=scale)
        self.duration_multiplier=float(duration_multiplier)
        self.cage_config=replace(self.cage_config,index_duration=self.cage_config.index_duration*duration_multiplier)

    def adjust_shape_reference(self,elapsed):
        if self.duration_multiplier==1.:return
        # 仅调整中指/无名指近掌关节 5、9；食指 1 由 cage 的独立轨迹调整。
        duration=self.config.unloaded_duration*self.duration_multiplier
        s=float(np.clip(elapsed/duration,0.,1.));idx=np.array([5,9])
        delta=self.hand.closed[idx]-self.hand.open_pose[idx]
        self.shape[idx]=self.hand.open_pose[idx]+delta*(s*s*(3.-2.*s))
        self.shape_velocity[idx]=delta*(6.*s*(1.-s)/duration)
        self.shape_acceleration[idx]=delta*(6.*(1.-2.*s)/duration**2) if s<1. else 0.
