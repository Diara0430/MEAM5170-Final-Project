"""Scenario-robust one-step arm filter for the moment of first contact.

``ContactPreviewFilter`` rebuilds the projectile from the delayed estimate inside the
arm filter's one-step MuJoCo prediction, and ``DeadlineArmFilter`` picks a torque whose
predicted joint accelerations stay within the limit. When the estimate is a few
millimetres or degrees off, the real first-contact step differs from the predicted one
(contact one step earlier, or on another part of the palm), the contact force is not in
the prediction, and the wrist (joint 6) exceeds 4 rad/s^2. That accounts for 98 % of the
remaining compliance failures.

Here the same candidate torque is simulated for several object states around the
estimate: the nominal one, the object shifted by +-``shift_m`` along the relative
approach direction (arriving earlier or later), and tilted by +-``tilt_deg``. The filter
minimises the worst-case violation over these scenarios (a scenario approach to a robust
constraint). Outside the 10 cm preview region it is identical to the nominal filter.
"""
from dataclasses import replace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from controllers.deadline_arm_filter import DeadlineArmFilter


class RobustContactFilter(DeadlineArmFilter):
    def __init__(self, model, observer, enabled, fast=False, refine=False, *, shift_m=.006, tilt_deg=4.,
                 aggregate="worst", nominal_weight=.6):
        super().__init__(model, observer, enabled, fast=fast, refine=refine)
        if not (np.isfinite([shift_m, tilt_deg]).all() and shift_m >= 0 and tilt_deg >= 0):
            raise ValueError("Scenario offsets must be finite and non-negative")
        self.shift_m, self.tilt_deg = shift_m, tilt_deg
        count = 2 * (shift_m > 0) + 2 * (tilt_deg > 0)
        self.extra = [mujoco.MjData(model) for _ in range(count)]
        if aggregate not in ("worst", "mean"):
            raise ValueError("aggregate must be 'worst' or 'mean'")
        self.scenarios = None
        self.scenario_weights = None
        rest = (1 - nominal_weight) / max(count, 1)
        self.weights = None if aggregate == "worst" else [nominal_weight] + [rest] * count
        self.robust_steps = 0

    def scenario_offsets(self, view):
        """(position shift, extra rotation) pairs for the non-nominal scenarios."""
        palm = view.body(self.palm)
        rotation = palm.xmat.reshape(3, 3)
        jac = np.empty((3, self.model.nv))
        mujoco.mj_jac(self.model, view, jac, None, palm.xpos + rotation @ self.offset, self.palm)
        flight = view.joint("flight")
        relative = flight.qvel[:3] - jac[:, self.dofs] @ view.qvel[self.dofs]
        approach = relative / max(float(np.linalg.norm(relative)), 1e-9)
        axis = np.cross(approach, rotation[:, 2])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(approach, rotation[:, 0])
        axis /= np.linalg.norm(axis)
        offsets = []
        if self.shift_m > 0:
            offsets += [(self.shift_m * approach, None), (-self.shift_m * approach, None)]
        if self.tilt_deg > 0:
            angle = np.deg2rad(self.tilt_deg)
            offsets += [(np.zeros(3), Rotation.from_rotvec(angle * axis)),
                        (np.zeros(3), Rotation.from_rotvec(-angle * axis))]
        return offsets

    def apply_filter(self, data, plan, t):
        # ContactPreviewFilter passes its reconstructed estimate state only in the preview region.
        if data is not self.robot_with_estimate or not self.extra:
            return super().apply_filter(data, plan, t)
        self.robust_steps += 1
        for view, (shift, tilt) in zip(self.extra, self.scenario_offsets(data)):
            mujoco.mj_copyData(view, self.model, data)
            flight = view.joint("flight")
            flight.qpos[:3] += shift
            if tilt is not None:
                current = Rotation.from_quat(np.roll(flight.qpos[3:], -1))
                flight.qpos[3:] = np.roll((tilt * current).as_quat(), 1)
            mujoco.mj_forward(self.model, view)
        self.scenarios = [data, *self.extra]
        self.scenario_weights = self.weights
        try:
            return super().apply_filter(data, plan, t)
        finally:
            self.scenarios = None
            self.scenario_weights = None

    def summary(self):
        return {"robust_steps": self.robust_steps}


class TightenedContactFilter(DeadlineArmFilter):
    """Constraint tightening near first contact (tube-MPC style margin).

    The scenario filter above fails because it actively braces against impulses that may
    not occur. Impact-aware controllers instead avoid reacting to the uncertain impact
    (Yang & Posa, impact-invariant control) and keep a worst-case margin to the hardware
    bound (Wang & Kheddar, impact-aware task-space QP). Here, only while the estimated
    object is inside the 10 cm preview region, the one-step acceleration bound is lowered
    from 3.8 to ``tight`` rad/s^2, so an unpredicted contact contribution of up to
    4 - ``tight`` still meets the 4 rad/s^2 criterion. Elsewhere it is the nominal filter.
    """

    def __init__(self, model, observer, enabled, fast=False, refine=False, *, tight=3.):
        super().__init__(model, observer, enabled, fast=fast, refine=refine)
        if not (np.isfinite(tight) and 0 < tight <= self.config.acceleration):
            raise ValueError("Tightened bound must be positive and not above the nominal bound")
        self.tight = tight
        self.tightened_steps = 0

    def apply_filter(self, data, plan, t):
        if data is not self.robot_with_estimate:
            return super().apply_filter(data, plan, t)
        nominal = self.config
        self.config = replace(nominal, acceleration=self.tight)
        self.tightened_steps += 1
        try:
            return super().apply_filter(data, plan, t)
        finally:
            self.config = nominal

    def summary(self):
        return {"tightened_steps": self.tightened_steps}
