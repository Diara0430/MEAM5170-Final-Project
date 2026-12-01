"""Torque-free rotation forecast and the irregular projectile shapes (needs MuJoCo)."""
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from controllers.box_rotation import BoxExtent, RotationTrack, as_wxyz, from_wxyz
from controllers.rigid_rotation import SupportExtent, TorqueFreeTrack, body_inertia
from scene_setup.scene import SHAPES, build_scene


def free_flight(shape, omega, seconds):
    model = build_scene(shape)
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0
    data = mujoco.MjData(model)
    flight = data.joint("flight")
    flight.qpos[:3] = [0., 0., 3.]
    flight.qpos[3:] = as_wxyz(Rotation.from_rotvec([.3, -.2, .5]))
    flight.qvel[3:] = omega
    mujoco.mj_forward(model, data)
    start = from_wxyz(flight.qpos[3:].copy())
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return model, start, from_wxyz(data.joint("flight").qpos[3:].copy()), data.joint("flight").qvel[3:].copy()


def exact_track(track, rotation, omega):
    """Load a known state, bypassing the noisy fit."""
    track.reference, track.reference_time, track.rate = rotation, 0., np.asarray(omega, float)
    return track


class ShapeTest(unittest.TestCase):
    def test_every_shape_has_centre_of_mass_at_origin_and_60_g(self):
        for shape in SHAPES:
            model = build_scene(shape)
            body = model.body("projectile")
            self.assertAlmostEqual(float(body.mass[0]), .06, places=6, msg=shape)
            self.assertLess(np.linalg.norm(body.ipos), 1e-6, msg=shape)

    def test_irregular_shapes_have_distinct_principal_inertias(self):
        for shape in ("ellipsoid", "rock"):
            inertia = np.sort(build_scene(shape).body("projectile").inertia)
            self.assertGreater(np.min(np.diff(inertia)) / inertia[-1], .1, msg=shape)

    def test_unknown_shape_rejected(self):
        with self.assertRaises(ValueError):
            build_scene("banana")


class TorqueFreeTest(unittest.TestCase):
    def test_matches_simulator_for_tumbling_rock(self):
        omega = np.array([6., -4., 3.])
        model, start, end, _ = free_flight("rock", omega, .4)
        track = exact_track(TorqueFreeTrack(None, 0., 0., body_inertia(model)), start, omega)
        constant = exact_track(RotationTrack(None, 0., 0.), start, omega)
        torque_free_error = np.rad2deg((end.inv() * track.at(.4)).magnitude())
        constant_error = np.rad2deg((end.inv() * constant.at(.4)).magnitude())
        self.assertLess(torque_free_error, .5)
        self.assertGreater(constant_error, 10 * torque_free_error)

    def test_principal_axis_spin_equals_constant_rate(self):
        model = build_scene("ellipsoid")       # principal frame equals body frame
        omega = np.array([0., 0., 8.])
        track = exact_track(TorqueFreeTrack(None, 0., 0., body_inertia(model)), Rotation.identity(), omega)
        constant = exact_track(RotationTrack(None, 0., 0.), Rotation.identity(), omega)
        self.assertLess((track.at(.5).inv() * constant.at(.5)).magnitude(), 1e-6)

    def test_angular_momentum_and_energy_conserved(self):
        model = build_scene("rock")
        inertia = body_inertia(model)
        omega = np.array([2., 7., -3.])
        start = Rotation.from_rotvec([.1, .2, .3])
        track = exact_track(TorqueFreeTrack(None, 0., 0., inertia), start, omega)
        momentum = start.as_matrix() @ inertia @ omega
        energy = omega @ inertia @ omega
        for when in (.25, .8, -.3):
            w = track.rate_at(when)
            self.assertLess(np.linalg.norm(track.at(when).as_matrix() @ inertia @ w - momentum),
                            1e-9 * np.linalg.norm(momentum))
            self.assertAlmostEqual(w @ inertia @ w, energy, delta=1e-3 * energy)

    def test_write_sets_pose_and_body_rate(self):
        model, start, end, rate = free_flight("ellipsoid", np.array([3., 5., -2.]), .3)
        track = exact_track(TorqueFreeTrack(None, 0., 0., body_inertia(model)), start, [3., 5., -2.])
        data = mujoco.MjData(model)
        track.write(data, .3)
        self.assertLess((from_wxyz(data.joint("flight").qpos[3:]).inv() * end).magnitude(), 1e-2)
        np.testing.assert_allclose(data.joint("flight").qvel[3:], rate, atol=.05)

    def test_no_estimate_before_frames(self):
        track = TorqueFreeTrack(np.random.default_rng(0), .02, 1., np.eye(3))
        self.assertIsNone(track.at(.1))
        self.assertIsNone(track.rate_at(.1))


class FixedTrack:
    def __init__(self, rotation):
        self.rotation = rotation

    def at(self, when):
        return self.rotation


class Holder:
    def __init__(self, rotation):
        self.preview_rotation = FixedTrack(rotation)


class SupportTest(unittest.TestCase):
    def test_matches_box_extent(self):
        model = build_scene("box")
        holder = Holder(Rotation.from_rotvec([.4, -.7, 1.1]))
        normal = np.array([.2, -.3, .93]) / np.linalg.norm([.2, -.3, .93])
        point = np.array([.4, .1, .3])
        np.testing.assert_allclose(SupportExtent(model, holder).adjust_target(point, normal, 0.),
                                   BoxExtent(model, holder).adjust_target(point, normal, 0.), atol=1e-12)

    def test_support_equals_farthest_surface_point_for_every_shape(self):
        rng = np.random.default_rng(3)
        for shape in ("ball", "box", "cylinder", "ellipsoid", "rock"):
            model = build_scene(shape)
            data = mujoco.MjData(model)
            centre = np.array([0., 0., 3.])         # away from the arm and floor
            data.joint("flight").qpos[:3] = centre
            mujoco.mj_forward(model, data)
            extent = SupportExtent(model, Holder(Rotation.identity()))
            gid = model.geom("projectile").id
            for _ in range(5):
                u = rng.normal(size=3)
                u /= np.linalg.norm(u)
                # Rays travelling along -u: the farthest hit along u is the support point.
                best = -np.inf
                geomid = np.zeros(1, np.int32)
                for d in rng.normal(size=(400, 3)) * .03:
                    start = centre + .5 * u + d
                    hit = mujoco.mj_ray(model, data, start, -u, None, 1, -1, geomid)
                    if hit >= 0 and geomid[0] == gid:
                        best = max(best, float(u @ (start - hit * u - centre)))
                support = extent.support(Rotation.identity(), u)
                self.assertGreaterEqual(support + 1e-6, best, msg=shape)
                self.assertLess(support - best, .004, msg=shape)


if __name__ == "__main__":
    unittest.main()
