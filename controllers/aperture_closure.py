"""Size-adaptive finger aperture for catching objects of different thickness.

``SphereCageClosure`` (and ``LeadClosure``) were designed around the 50 mm ball: the index finger
stops at a fixed goal (64 % of the closed pose) to leave the thumb a channel, and without tactile
sensing the thumb stays at its preshape (78 % closed). Scanned objects thinner than ~26 mm then sit
in the remaining index-thumb gap and slide out 0.35-0.7 s into the hold (``results/scanned``).

Grasp-planning work sets the hand aperture from object dimensions (e.g. arXiv:2011.08361: the
virtual-finger distance follows the object size within a range). Here the known object model's
thickness ``d`` (shortest extent of its collision shape) sets a closure fraction

    alpha = clip((design - d) / (design - minimum), 0, 1)

and, from ``start`` seconds after the closure clock began (about the moment of contact with the
115 ms lead), the index and/or thumb position targets are blended over ``ramp`` seconds from the
nominal command toward ``goal + alpha * (closed - goal)``. Objects at least ``design`` thick keep
the nominal behaviour exactly. The finger actuators are torque-limited position servos, so a
finger stops at the object surface. Model-based geometry only; no learning, no tactile input.
"""
import mujoco
import numpy as np

from controllers.lead_closure import LeadClosure


def object_thickness(model, geom="projectile"):
    """Shortest extent (m) of the object's collision shape, from the known model."""
    g = model.geom(geom).id
    kind, size = model.geom_type[g], model.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        return float(np.ptp(model.mesh_vert[start:start + count], axis=0).min())
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(2 * size[0])
    if kind in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return float(2 * size.min())
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(2 * min(size[0], size[1]))
    raise ValueError("Unsupported object geometry")


class ApertureClosure(LeadClosure):
    def __init__(self, model, hand, *, thickness=None, design=.050, minimum=.010, start=.12, ramp=.15,
                 fingers=("index", "thumb"), **kwargs):
        super().__init__(model, hand, **kwargs)
        if not 0 < minimum < design or start < 0 or ramp <= 0 or not set(fingers) <= {"index", "thumb"}:
            raise ValueError("Invalid aperture parameters")
        self.thickness = object_thickness(model) if thickness is None else float(thickness)
        self.alpha = float(np.clip((design - self.thickness) / (design - minimum), 0., 1.))
        self.start, self.ramp, self.fingers = start, ramp, tuple(fingers)
        closed = hand.closed
        self.targets = {"index": (np.arange(4), self.index_goal + self.alpha * (closed[:4] - self.index_goal)),
                        "thumb": (np.arange(12, 16), self.prepose + self.alpha * (closed[12:] - self.prepose))}

    def command(self, model, data, elapsed):
        super().command(model, data, elapsed)
        if self.alpha <= 0:
            return
        if self.early is not None:                # LeadClosure's clock: time since closure began
            elapsed = float(data.time) - self.early
        s = float(np.clip((elapsed - self.start) / self.ramp, 0., 1.))
        if s <= 0:
            return
        s = s * s * (3 - 2 * s)
        for name in self.fingers:
            joints, target = self.targets[name]
            ids = np.asarray(self.hand.ids)[joints]
            blended = (1 - s) * data.ctrl[ids] + s * target
            data.ctrl[ids] = np.clip(blended, self.hand.limits[joints, 0], self.hand.limits[joints, 1])

    def diagnostics(self):
        return dict(super().diagnostics(), aperture_alpha=self.alpha, object_thickness_mm=1000 * self.thickness)
