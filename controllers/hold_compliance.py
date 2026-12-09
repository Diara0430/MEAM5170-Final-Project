"""Opt-in, contact-signal-triggered reduction of finger servo stiffness.

This adjusts position-actuator commands to approximate reduced proportional and
derivative gains without altering shared MuJoCo model parameters. It reads joint
positions and velocities only. It does not sense or regulate contact forces.
"""
import numpy as np

from controllers.lead_closure import LeadClosure


def compliant_target(q, velocity, target, kp, kd, scale):
    """Map a reduced-gain PD torque into the unchanged position-actuator command.

    The result is clamped between measured position and the original target to
    avoid issuing an additional target in the opposite joint direction. Clamping
    can make the realized damping differ from the desired square-root scaling.
    """
    q, velocity, target, kp, kd = map(lambda x: np.asarray(x, dtype=float), (q, velocity, target, kp, kd))
    if not 0. < scale <= 1. or np.any(kp <= 0):
        raise ValueError('Scale must be in (0, 1] and position gains positive')
    command = q + scale*(target-q) + (1.-np.sqrt(scale))*(kd/kp)*velocity
    return np.clip(command, np.minimum(q, target), np.maximum(q, target))


class HoldComplianceClosure(LeadClosure):
    """Gently relax finger position gains after delayed contact detection."""
    def __init__(self, model, hand, *, hold_delay=.30, gain_scale=.75, ramp_s=.08, **kwargs):
        super().__init__(model, hand, **kwargs)
        if hold_delay < 0. or not .0 < gain_scale <= 1. or ramp_s < .05:
            raise ValueError('Invalid hold delay, gain scale, or ramp duration')
        self.hold_delay, self.gain_scale, self.ramp_s = hold_delay, gain_scale, ramp_s
        self.detected_at = None
        self._hold_ids = np.asarray(hand.ids)
        self._hold_limits = np.asarray(hand.limits).copy()
        joints = model.actuator_trnid[self._hold_ids, 0]
        self._hold_qadr = model.jnt_qposadr[joints]
        self._hold_dofs = model.jnt_dofadr[joints]
        self._hold_kp = model.actuator_gainprm[self._hold_ids, 0].copy()
        self._hold_kd = -model.actuator_biasprm[self._hold_ids, 2].copy()
        if np.any(self._hold_kp <= 0.):
            raise ValueError('Hold compliance requires positive position gains')

    def contact_detected(self, now):
        """Called at the first available contact signal, never the hidden impact time."""
        if self.detected_at is None:
            self.detected_at = float(now)

    def command(self, model, data, elapsed):
        super().command(model, data, elapsed)
        if self.detected_at is None:
            return
        age = float(data.time) - self.detected_at - self.hold_delay
        u = float(np.clip(age / self.ramp_s, 0., 1.))
        smooth = u*u*(3.-2.*u)
        scale = 1. - smooth*(1.-self.gain_scale)
        if scale >= 1.:
            return
        ids = self._hold_ids
        target = compliant_target(data.qpos[self._hold_qadr], data.qvel[self._hold_dofs],
                                  data.ctrl[ids], self._hold_kp, self._hold_kd, scale)
        data.ctrl[ids] = np.clip(target, self._hold_limits[:, 0], self._hold_limits[:, 1])

