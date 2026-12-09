"""Opt-in predictive-window arm-filter constraint tightening; no learning."""
from dataclasses import replace
import numpy as np
from controllers.deadline_arm_filter import DeadlineArmFilter


def in_predicted_window(estimate, palm_center_z, t, half_window=.020):
    if estimate is None: return False
    crossing=estimate.descending_crossing(float(palm_center_z))
    return crossing is not None and abs(t-crossing)<=half_window+1e-10


class PredictiveWindowFilter(DeadlineArmFilter):
    """Tighten the one-step acceleration target near the estimated height crossing.

    The crossing is computed only from the delayed camera estimate and robot palm pose.
    This is a model-based margin, not a guarantee of physical acceleration compliance.
    """
    def __init__(self, model, observer, enabled, fast=False, refine=False, *, tight=2.5, half_window=.020):
        super().__init__(model,observer,enabled,fast=fast,refine=refine)
        if not np.isfinite([tight,half_window]).all() or not 0 < tight <= self.config.acceleration or half_window<=0:
            raise ValueError('Invalid predictive-window margin')
        self.tight=tight;self.half_window=half_window;self.window_steps=0
    def apply_filter(self,data,plan,t):
        palm=data.body(self.palm);center=palm.xpos+palm.xmat.reshape(3,3)@self.offset
        if not in_predicted_window(self.observer.estimate,center[2],t,self.half_window):
            return super().apply_filter(data,plan,t)
        nominal=self.config;self.config=replace(nominal,acceleration=self.tight);self.window_steps+=1
        try:return super().apply_filter(data,plan,t)
        finally:self.config=nominal
    def summary(self):return {'predictive_window_steps':self.window_steps}
