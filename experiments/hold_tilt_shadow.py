"""Score ideal rigid palm tilts on recorded hold contacts. Commands are unchanged."""

import argparse
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from controllers import timing
from controllers.contact_closure import ContactClosure
from controllers.hand import LeapHand
from experiments import contact_preview, shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


CANDIDATES = ((0, 0), (5, 0), (-5, 0), (0, 5), (0, -5),
              (10, 0), (-10, 0), (0, 10), (0, -10))
SAMPLES_MS = (400, 600, 800)
FRICTION_SCALES = (0.5, 1.0)
GROUP_CAP_N = 3.0
MIN_GAIN = 0.15


def load_factor(contacts, gravity, mass, radius, friction_scale, group_cap=GROUP_CAP_N):
    """Largest multiple of current weight balanced by the fixed contact set."""
    if not contacts:
        return 0.0
    wrench_blocks = []
    for group, offset, basis, mu in contacts:
        # 接触力沿四条内接摩擦锥边分解，合力矩以物体质心为原点。
        n, t1, t2 = basis.T
        rays = np.array([n + mu[0]*friction_scale*t1, n - mu[0]*friction_scale*t1,
                         n + mu[1]*friction_scale*t2, n - mu[1]*friction_scale*t2])
        wrench_blocks.append(np.hstack((rays, np.cross(offset, rays)/radius)).T)
    wrench = np.hstack(wrench_blocks)
    # 法向力预算按手指或手掌分组，避免多个碰撞点凭空增加预算。
    groups = sorted({contact[0] for contact in contacts})
    caps = np.zeros((len(groups), wrench.shape[1] + 1))
    for i, contact in enumerate(contacts):
        caps[groups.index(contact[0]), 4*i:4*i+4] = 1.0
    weight = np.r_[-mass*np.asarray(gravity), np.zeros(3)]
    objective = np.r_[np.zeros(wrench.shape[1]), -1.]
    result = linprog(objective, A_eq=np.column_stack((wrench, -weight)),
                     b_eq=np.zeros(6), A_ub=caps, b_ub=np.full(len(groups), group_cap),
                     bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError(f"Gravity load LP failed: {result.message}")
    return float(result.x[-1])


def candidate_scores(contacts, palm, gravity, mass, radius):
    for pitch, roll in CANDIDATES:
        # 共转模型中接触相对几何固定，等价于将重力逆旋转到原来的接触坐标。
        local = Rotation.from_euler("xy", [pitch, roll], degrees=True).as_matrix()
        effective_gravity = (palm @ local @ palm.T).T @ gravity
        reduced, nominal = [load_factor(contacts, effective_gravity, mass, radius, scale)
                            for scale in FRICTION_SCALES]
        yield dict(palm_x_deg=pitch, palm_y_deg=roll,
                   load_factor_half_mu=reduced, load_factor_nominal_mu=nominal)


class SnapshotRecorder:
    def __init__(self, model):
        self.mapping = ContactClosure(model, LeapHand(model))
        self.body = model.body("projectile").id
        self.snapshots = []
        self.steps = {round(ms/1000/model.opt.timestep): ms for ms in SAMPLES_MS}

    def observe(self, model, data, t, onset, close, velocity, reference):
        ms = self.steps.get(round((t-onset)/model.opt.timestep))
        if ms is None:
            return
        center = data.body(self.body).xipos.copy()
        palm = data.body(self.mapping.palm).xmat.reshape(3, 3).copy()
        contacts = []
        force = np.empty(6)
        for index, contact in enumerate(data.contact):
            if self.mapping.projectile not in (contact.geom1, contact.geom2) or contact.efc_address < 0:
                continue
            object_second = contact.geom2 == self.mapping.projectile
            other = contact.geom1 if object_second else contact.geom2
            if other not in self.mapping.group:
                continue
            mujoco.mj_contactForce(model, data, index, force)
            if force[0] >= .02:
                contacts.append((self.mapping.group[other], contact.pos.copy()-center,
                                 (1 if object_second else -1)*contact.frame.reshape(3, 3).T.copy(),
                                 contact.friction[:2].copy()))
        # 两个刚体在质心处的相对速度用于筛掉仍在快速运动的抓取。
        linear_obj, angular_obj, linear_palm, angular_palm = (
            np.empty((3, model.nv)) for _ in range(4))
        mujoco.mj_jac(model, data, linear_obj, angular_obj, center, self.body)
        mujoco.mj_jac(model, data, linear_palm, angular_palm, center, self.mapping.palm)
        self.snapshots.append((ms, contacts, palm,
            float(np.linalg.norm((linear_obj-linear_palm) @ velocity)),
            float(np.linalg.norm((angular_obj-angular_palm) @ velocity))))


def run_throw(model, seed, case, pos, vel, profile, shape):
    recorder = SnapshotRecorder(model)
    original = contact_preview.run_case

    def instrumented(*args, **kwargs):
        observe = kwargs["step_observer"]

        def both(*step):
            observe(*step)
            recorder.observe(*step)

        kwargs["step_observer"] = both
        return original(*args, **kwargs)

    with patch.object(contact_preview, "run_case", instrumented):
        score = shape_catch.simulate(model, seed, case, pos, vel, profile, "support", shape=shape)
    return score, recorder.snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cases", type=int, nargs="+", choices=range(8), required=True)
    parser.add_argument("--profiles", nargs="+", choices=("normal", "noisy"), required=True)
    parser.add_argument("--shapes", nargs="+", choices=("box", "cylinder", "ellipsoid", "rock"), required=True)
    parser.add_argument("--check-baseline", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for values in (args.cases, args.profiles, args.shapes):
        if len(set(values)) != len(values):
            parser.error("Cases, profiles and shapes must be unique.")
    timing.set_mode("fixed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trials, snapshots, scores = [], [], []
    for shape in args.shapes:
        model = build_scene(shape)
        center = capture_center(initial(model))
        mass = model.body_mass[model.body("projectile").id]
        radius = model.geom_rbound[model.geom("projectile").id]
        gravity = model.opt.gravity.copy()
        for case, pos, vel, *_ in throws(center, gravity, args.seed):
            if case not in args.cases:
                continue
            for profile in args.profiles:
                identity = dict(seed=args.seed, shape=shape, case=case, profile=profile)
                result, raw = run_throw(model, args.seed, case, pos, vel, profile, shape)
                keys = ("accepted", "first_contact_s", "held", "qualified", "drift_mm",
                        "peak_speed", "peak_accel", "joint_margin_rad", "force_fraction")
                if args.check_baseline:
                    base = shape_catch.simulate(model, args.seed, case, pos, vel, profile, "support", shape=shape)
                    if any(base[key] != result[key] for key in keys):
                        raise AssertionError(f"Observer changed the baseline for {identity}")
                trials.append(dict(**identity, **{key:result[key] for key in keys},
                                   observed_snapshots=len(raw), baseline_checked=int(args.check_baseline)))
                for ms, contacts, palm, velocity, omega in raw:
                    groups = len({contact[0] for contact in contacts})
                    ready = bool(result["accepted"] and groups >= 2 and velocity <= .05 and omega <= 1.)
                    state = dict(**identity, ms=ms, loaded_points=len(contacts), loaded_groups=groups,
                                 relative_speed_m_s=velocity, relative_angular_rad_s=omega, ready=int(ready))
                    best = None
                    gain = None
                    if ready:
                        candidates = list(candidate_scores(contacts, palm, gravity, mass, radius))
                        original = candidates[0]["load_factor_half_mu"]
                        best = max(candidates, key=lambda candidate: candidate["load_factor_half_mu"])
                        gain = best["load_factor_half_mu"] - original
                        scores.extend(dict(**identity, ms=ms, **candidate) for candidate in candidates)
                    snapshots.append(dict(**state, x_deg=best["palm_x_deg"] if best else None,
                                          y_deg=best["palm_y_deg"] if best else None,
                                          level_load_factor=(original if ready else None),
                                          gain_in_body_weights=gain,
                                          recommended=int(ready and gain >= MIN_GAIN
                                                          and best["load_factor_half_mu"] >= 1.)))
                print(identity, "held", result["held"], "snapshots", len(raw), flush=True)
    for name, rows in (("trials", trials), ("snapshots", snapshots), ("angles", scores)):
        if rows:
            save(args.output_dir/f"{name}.csv", rows)


if __name__ == "__main__":
    main()
