"""Post-catch cradle: tilt the wrist back and push the palm forward while the arm stops.

Scanned objects that are lost mostly land near the capture point and then slide towards the
palm heel during the hold, out of the closing fingers' reach (``results/scanned``). At the catch
pose the palm faces up, the fingers (palm +x) point back towards the robot and the heel towards
the thrower. Two post-contact motions move the object into the finger cage:

* wrist tilt back: rotate the palm about the axis that lowers the finger end (axis x_palm x down)
  by ``tilt`` rad, so gravity rolls the object towards the fingers;
* push forward: translate the palm ``push`` m towards the heel side (palm -x, projected on the
  horizontal plane), sliding the palm under the object.

This follows the compliant-catching idea of continuing to move with the object after impact and
shaping the post-impact phase instead of stopping stiffly (CushionCatch, arXiv:2409.14754;
AthenaZero, arXiv:2609.19194; preemptive impact reduction + contact impedance, arXiv:2212.03545),
done here as a model-based joint trajectory: the stop of ``FollowThrough`` plus a quintic offset
dq = J^+ [push; tilt] computed with the palm Jacobian at the contact configuration (damped least
squares). The offset starts ``delay`` s after contact and lasts long enough that its peak joint
acceleration stays below ``acceleration`` (3 rad/s^2 by default, under the 4 rad/s^2 limit of the
pass criteria). No learning is used.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from controllers.follow_through import FollowThrough, StopReference

QUINTIC_PEAK_ACCEL = 5.7735       # max |d2/ds2 (10 s^3 - 15 s^4 + 6 s^5)|


@dataclass(frozen=True)
class CradleFollowThrough(FollowThrough):
    model: object = None
    tilt: float = .15             # rad, finger end down
    push: float = .03             # m, palm towards the heel side (forward)
    delay: float = .05            # s after contact
    min_duration: float = .40     # s
    acceleration: float = 3.      # rad/s^2, peak joint acceleration of the offset
    damping: float = .02
    probe: object = field(default=None, compare=False)

    def __post_init__(self):
        super().__post_init__()
        if self.model is None:
            raise ValueError("CradleFollowThrough needs the model")
        # Negative tilt / push reverse the direction (finger end up, palm towards the fingers).
        if self.delay < 0 or self.min_duration <= 0 or self.acceleration <= 0:
            raise ValueError("Invalid cradle parameters")
        object.__setattr__(self, "probe", mujoco.MjData(self.model))
        qadr = np.array([self.model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
        dofs = np.array([self.model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        object.__setattr__(self, "qadr", qadr)
        object.__setattr__(self, "dofs", dofs)

    def offset(self, position):
        """Joint offset for the cradle motion at arm configuration ``position`` (7 joints)."""
        m, d = self.model, self.probe
        d.qpos[:] = 0.
        d.qpos[self.qadr] = position
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        palm = m.body("hand/palm_lower").id
        rotation = d.xmat[palm].reshape(3, 3)
        fingers, down = rotation[:, 0], np.array([0., 0., -1.])
        axis = np.cross(fingers, down)
        axis = axis / max(np.linalg.norm(axis), 1e-9)
        heel = -fingers.copy()
        heel[2] = 0.
        heel = heel / max(np.linalg.norm(heel), 1e-9)
        jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, d.xpos[palm], palm)
        jac = np.vstack((jp[:, self.dofs], jr[:, self.dofs]))
        twist = np.concatenate((self.push * heel, self.tilt * axis))
        return jac.T @ np.linalg.solve(jac @ jac.T + self.damping ** 2 * np.eye(6), twist)

    def reference_from_state(self, now, position, velocity):
        stop = super().reference_from_state(now, position, velocity)
        delta = self.offset(position) if (self.tilt or self.push) else np.zeros_like(position)
        peak = float(np.max(np.abs(delta))) if delta.size else 0.
        duration = max(self.min_duration, np.sqrt(QUINTIC_PEAK_ACCEL * peak / self.acceleration)) if peak else 0.
        return CradleReference(stop, now + self.delay, duration, delta)


class CradleReference:
    """Stop reference plus a quintic joint offset (``reference(t) -> q, v, a``)."""

    def __init__(self, stop: StopReference, start, duration, delta):
        self.stop, self.start, self.duration, self.delta = stop, start, duration, delta

    def reference(self, t):
        q, v, a = self.stop.reference(t)
        if self.duration <= 0:
            return q, v, a
        s = float(np.clip((t - self.start) / self.duration, 0., 1.))
        h = s ** 3 * (10 - 15 * s + 6 * s * s)
        hd = 30 * s * s * (1 - s) ** 2 / self.duration if 0 < s < 1 else 0.
        hdd = 60 * s * (1 - s) * (1 - 2 * s) / self.duration ** 2 if 0 < s < 1 else 0.
        return q + h * self.delta, v + hd * self.delta, a + hdd * self.delta
