"""Free-flight orientation forecast: constant body rate vs. torque-free (Euler) prediction.

No arm and no contact: the projectile flies alone in MuJoCo. Both trackers receive the
same delayed, noisy orientation frames (50 Hz, 20 ms latency, 1 deg per axis by default)
and fit the same 7-frame local rate; they differ only in how they extrapolate. Errors are
measured against the simulated pose at 100, 200 and 400 ms after each estimate, as the
rotation angle and as the largest displacement of any surface point (what the palm meets).

  python -m experiments.rotation_forecast --output-dir results/rotation_forecast
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from controllers.box_rotation import RotationTrack, as_wxyz, from_wxyz
from controllers.rigid_rotation import TorqueFreeTrack, body_inertia
from experiments.contact_impulse import write_rows
from scene_setup.scene import SHAPES, build_scene

HORIZONS = (.1, .2, .4)
SPINS = (2., 5., 10.)          # rad/s; thrown bottles and tools often spin at 5-15 rad/s


def surface_points(model, count=400, seed=0):
    """Points on the projectile surface in the body frame (for the displacement metric)."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gid = model.geom("projectile").id
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    origin = data.xpos[model.body("projectile").id].copy()
    xmat = data.xmat[model.body("projectile").id].reshape(3, 3)
    points = []
    geomid = np.zeros(1, dtype=np.int32)
    for d in directions:
        start = origin + .2 * (xmat @ d)
        distance = mujoco.mj_ray(model, data, start, -(xmat @ d), None, 1, -1, geomid)
        if distance >= 0 and geomid[0] == gid:
            points.append(xmat.T @ (start - distance * (xmat @ d) - origin))
    return np.array(points)


def launch(model, seed, throw, spin):
    rng = np.random.default_rng([seed, throw, 777])
    data = mujoco.MjData(model)
    flight = data.joint("flight")
    flight.qpos[:3] = [0., 0., 3.]
    flight.qpos[3:] = as_wxyz(Rotation.random(random_state=rng))
    axis = rng.normal(size=3)
    flight.qvel[:3] = [0., 0., 2.]
    flight.qvel[3:] = spin * axis / np.linalg.norm(axis)
    mujoco.mj_forward(model, data)
    return data


def run(model, shape, seed, throw, spin, points, noise_deg, latency, duration=1.0):
    data = launch(model, seed, throw, spin)
    dt = model.opt.timestep
    camera = round(.020 / dt)
    trackers = {"constant": RotationTrack(np.random.default_rng([seed, throw, 11]), latency, noise_deg),
                "torque_free": TorqueFreeTrack(np.random.default_rng([seed, throw, 11]), latency, noise_deg,
                                               body_inertia(model))}
    truth = {}
    forecasts = []   # (estimate time, horizon, {name: predicted rotation}) made at that time
    for k in range(round(duration / dt) + 1):
        t = k * dt
        quat = data.joint("flight").qpos[3:].copy()
        truth[k] = from_wxyz(quat)
        if k % camera == 0:
            for tracker in trackers.values():
                tracker.sample(t, quat)
            if trackers["constant"].reference is not None and t <= duration - max(HORIZONS) + 1e-9:
                for horizon in HORIZONS:
                    forecasts.append((t, horizon, {n: tr.at(t + horizon) for n, tr in trackers.items()}))
        mujoco.mj_step(model, data)
    rows = []
    for t, horizon, predicted in forecasts:
        actual = truth[round((t + horizon) / dt)]
        row = dict(shape=shape, seed=seed, throw=throw, spin_rad_s=spin, time_s=t, horizon_s=horizon)
        for name, rotation in predicted.items():
            row[f"{name}_angle_deg"] = np.rad2deg((actual.inv() * rotation).magnitude())
            row[f"{name}_surface_mm"] = 1000 * float(np.max(np.linalg.norm(
                actual.apply(points) - rotation.apply(points), axis=1)))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=list(SHAPES), default=["box", "cylinder", "ellipsoid", "rock"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--throws", type=int, default=10)
    parser.add_argument("--noise-deg", type=float, default=1.)
    parser.add_argument("--latency", type=float, default=.020)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for shape in args.shapes:
        model = build_scene(shape)
        points = surface_points(model)
        model.geom_contype[:] = 0        # free flight only
        model.geom_conaffinity[:] = 0
        for seed in args.seeds:
            for throw in range(args.throws):
                for spin in SPINS:
                    rows += run(model, shape, seed, throw, spin, points, args.noise_deg, args.latency)
    write_rows(args.output_dir / "forecasts.csv", rows)
    summary = []
    for shape in args.shapes:
        for spin in SPINS:
            for horizon in HORIZONS:
                group = [r for r in rows if r["shape"] == shape and r["spin_rad_s"] == spin and r["horizon_s"] == horizon]
                entry = dict(shape=shape, spin_rad_s=spin, horizon_s=horizon, n=len(group))
                for name in ("constant", "torque_free"):
                    for metric in ("angle_deg", "surface_mm"):
                        values = np.array([r[f"{name}_{metric}"] for r in group])
                        entry[f"{name}_{metric}_median"] = float(np.median(values))
                        entry[f"{name}_{metric}_p90"] = float(np.percentile(values, 90))
                summary.append(entry)
                print(f'{shape:9s} spin {spin:4.1f} +{int(1000*horizon):3d} ms  surface median '
                      f'{entry["constant_surface_mm_median"]:6.1f} -> {entry["torque_free_surface_mm_median"]:6.1f} mm, '
                      f'p90 {entry["constant_surface_mm_p90"]:6.1f} -> {entry["torque_free_surface_mm_p90"]:6.1f} mm')
    write_rows(args.output_dir / "summary.csv", summary)


if __name__ == "__main__":
    main()
