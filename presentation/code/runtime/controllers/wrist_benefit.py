"""Identify useful cuboid wrist turns from the *neutral* plan and delayed camera fit."""
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from controllers.arm_reference_tracker import ArmReferenceTracker
from controllers.hand import LeapHand
from controllers.palm_aim import PalmAimRecovery
from controllers.palm_yaw import bounded_edge_yaw
from controllers.sphere_cage import SphereCageClosure


# The geometry can first touch more than one group in the same time step.
GROUPS = ("palm", "index", "middle", "ring", "thumb")


def first_parts(data, projectile, groups):
    seen = set()
    for contact in data.contact:
        if contact.dist > 0:
            continue
        a, b = contact.geom1, contact.geom2
        other = b if a == projectile else a if b == projectile else None
        if other in groups:
            seen.add(groups[other] + 1)
    return "+".join(GROUPS[i] for i in sorted(seen))


def reserve(torque, limits):
    lo, hi = limits
    return float(min(hi-torque, torque-lo))


class ContactFeatures:
    def __init__(self, model):
        self.model = model
        self.probe = mujoco.MjData(model)
        self.tracker = ArmReferenceTracker(model)
        hand = LeapHand(model)
        closure = SphereCageClosure(model, hand)
        self.shape = hand.open_pose.copy()
        self.shape[closure.middle] = closure.config.preshape_angle
        self.shape[12:] = closure.prepose
        self.groups = closure.support.group
        self.projectile = model.geom("projectile").id
        self.fingers = [model.joint(f"hand/{i}").qposadr[0] for i in range(16)]
        self.finger_vel = [model.joint(f"hand/{i}").dofadr[0] for i in range(16)]
        self.limits = model.actuator("act6").forcerange.copy()

    def at(self, plan, obs, t):
        d = self.probe
        q, v, a = plan.reference(t)
        d.qpos[self.tracker.qadr] = q
        d.qvel[self.tracker.dofs] = v
        pos, speed = obs.estimate.at(t)
        flight = d.joint("flight")
        flight.qpos[:3], flight.qvel[:3] = pos, speed
        obs.rotation_track.write(d, t)
        mujoco.mj_fwdPosition(self.model, d)
        return first_parts(d, self.projectile, self.groups), a

    def predict(self, robot, plan, obs):
        if obs.estimate is None or obs.rotation_track.rate is None:
            return None
        d, tr = self.probe, self.tracker
        mujoco.mj_copyData(d, self.model, robot)
        d.qpos[self.fingers], d.qvel[self.finger_vel] = self.shape, 0.
        # Look for onset rather than a deeply intersecting shape at the nominal intercept.
        for offset in range(-68, 53, 4):
            t = plan.intercept_time + .001*offset
            parts, _ = self.at(plan, obs, t)
            if parts:
                if offset == -68:
                    return None
                for ms in (-3, -2, -1, 0):
                    parts, acc = self.at(plan, obs, t + ms*.001)
                    if parts:
                        break
                # Feedforward torque just before loading. Remove forecast box contact
                # from inverse dynamics; actuator gear is one on this robot.
                d.joint("flight").qpos[:3] = [4.,4.,4.]
                d.joint("flight").qvel[:] = 0.
                d.qacc[:] = 0.
                d.qacc[tr.dofs] = acc
                mujoco.mj_inverse(self.model, d)
                tau = float(d.qfrc_inverse[tr.dofs[5]])
                return parts, reserve(tau, self.limits)
        return None


def design(parts, margin, median, scale, method):
    flags = np.array([float(name in parts.split("+")) for name in GROUPS])
    z = float(np.clip((margin-median)/scale, -3., 3.))
    if method == "torque":
        return np.array([1., z])
    if method == "finger":
        return np.r_[1.,flags]
    if method == "both":
        return np.r_[1.,z,flags,z*flags]
    raise ValueError("Unknown feature set")


def predict_gain(features, rule):
    parts, margin = features
    x = design(parts, margin, rule["median"], rule["scale"], rule["method"])
    return x @ np.asarray(rule["coef"])


def use_turn(features, rule):
    if features is None:
        return False
    if rule["method"] == "palm_ring":
        return {"palm","ring"} <= set(features[0].split("+"))
    qualified, held = predict_gain(features, rule)
    return bool(qualified > .035 and held >= -.01)


class BenefitYaw(PalmAimRecovery):
    def __init__(self, *args, mode, benefit_rule=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode, self.benefit_rule = mode, benefit_rule
        self.feature_model = ContactFeatures(self.model)
        self.delivered_neutral = None
        self.features = self.decision_s = self.feature_ms = None
        self.requested_angle = 0.
        self.available_angle = 0.
        self.delivered_turn = False

    def solve(self, data, p, v, now, previous, durations=None):
        started = time.perf_counter()
        neutral = self.delivered_neutral
        if (self.decision_s is None and .22-1e-9 <= now <= .60 and neutral is not None
                and neutral.intercept_time-now >= .22 and self.observer.rotation_track.rate is not None):
            self.decision_s = float(now)
            self.features = self.feature_model.predict(data, neutral, self.observer)
            if self.features is not None:
                future = self.observer.rotation_track.at(neutral.intercept_time)
                angle = bounded_edge_yaw(self.orientation, future)
                self.available_angle = angle if abs(angle) >= 1. else 0.
                if self.mode == "turn" or (self.mode == "select" and use_turn(self.features,self.benefit_rule)):
                    self.requested_angle = self.available_angle
                    self.orientation = self.orientation @ Rotation.from_rotvec(
                        [0.,0.,np.deg2rad(self.requested_angle)]).as_matrix()
            self.feature_ms = 1000*(time.perf_counter()-started)
        plan, info = super().solve(data,p,v,now,previous,durations)
        if plan is not None:
            plan.benefit_yaw = self.requested_angle
        info["wall_s"] = time.perf_counter()-started
        return plan,info

    def on_applied(self, plan, now):
        super().on_applied(plan, now)
        if getattr(plan,"benefit_yaw",0.):
            self.delivered_turn = True
        else:
            self.delivered_neutral = plan
