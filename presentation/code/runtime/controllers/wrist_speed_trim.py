"""A bounded joint-six velocity trim at the current MPC endpoint."""

from dataclasses import replace
import time

import mujoco
import numpy as np

from controllers.fixed_point_trim import FixedPointTrim


class WristSpeedTrim(FixedPointTrim):
    """Reduce terminal wrist speed without moving the planned contact pose."""

    joint_index = 5
    minimum_speed_rad_s = .12
    maximum_trim_rad_s = .060
    maximum_palm_speed_change_m_s = .012
    maximum_planned_accel_increase_rad_s2 = .10

    def refine(self, data, plan, mpc, now, deadline):
        duration = plan.intercept_time - plan.observation_time
        joint = self.joint_index
        end_q, end_v, _ = plan.reference(plan.intercept_time)
        speed = abs(end_v[joint])
        if not .10 <= duration <= .65 or speed < self.minimum_speed_rad_s:
            return plan
        self.attempts += 1
        cutoff = deadline - .0006
        if time.perf_counter() >= cutoff - .0010:
            self.budget += 1
            return plan

        checker, model, probe = mpc.checker, self.model, self.probe
        mujoco.mj_copyData(probe, model, data)
        probe.qpos[checker.qadr] = end_q
        mujoco.mj_fwdPosition(model, probe)
        palm = probe.body(checker.palm)
        center = palm.xpos + palm.xmat.reshape(3, 3) @ checker.local_capture
        mujoco.mj_jac(model, probe, self.jac, None, center, checker.palm)
        sensitivity = float(np.linalg.norm(self.jac[:, checker.dofs[joint]]))
        gain = min(self.maximum_trim_rad_s, .30 * speed, .12 * duration,
                   self.maximum_palm_speed_change_m_s / max(sensitivity, 1.e-9))
        if gain < .012:
            return plan
        delta = np.zeros(7)
        delta[joint] = -np.copysign(gain, end_v[joint])
        # The two phase changes cancel position displacement at the final time.
        candidate = replace(plan, first=plan.first - delta / duration,
                            second=plan.second + 3. * delta / duration)
        old_peak = max(abs(plan.first[joint]), abs(plan.second[joint]))
        new_peak = max(abs(candidate.first[joint]), abs(candidate.second[joint]))
        if (new_peak - old_peak > self.maximum_planned_accel_increase_rad_s2
                or not mpc.follow_through.fits(end_q, end_v + delta, checker.lower, checker.upper)):
            return plan
        checked = self._check(candidate, mpc, cutoff)
        if time.perf_counter() >= cutoff:
            self.budget += 1
            return plan
        if not checked:
            return plan
        q_final, v_final, _ = candidate.reference(plan.intercept_time)
        if not (np.allclose(q_final, end_q, atol=1.e-9, rtol=0.)
                and np.allclose(v_final, end_v + delta, atol=1.e-9, rtol=0.)):
            raise ValueError('Joint-six trim changed the planned endpoint')
        self.proposed += 1
        if self.shadow:
            return plan
        candidate.trim_gain = gain
        mpc.last_solution = np.r_[candidate.first, candidate.second]
        return candidate

    def summary(self):
        return dict(wrist_trim_attempts=self.attempts, wrist_trim_budget_skips=self.budget,
                    wrist_trim_feasible=self.proposed, wrist_trim_delivered=self.delivered,
                    wrist_trim_mean_delivered_rad_s=self.speed_gains / self.delivered if self.delivered else None)
