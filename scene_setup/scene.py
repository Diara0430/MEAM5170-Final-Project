"""3D catching scene. Run with --help for launch options."""
import argparse
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


MODELS = Path(__file__).resolve().parent / "models"
SCANNED = Path(__file__).resolve().parent / "scanned_objects"
ARM_HOME = [0, -0.247, 0, 0.909, 0, 1.15644, 0]


def load_model(folder, xml):
    directory = MODELS / folder
    assets = {p.name: p.read_bytes() for p in (directory / "assets").iterdir()}
    return mujoco.MjSpec.from_string((directory / xml).read_text(encoding="utf-8"), assets=assets)


def build_scene(shape):
    arm = load_model("ufactory_xarm7", "xarm7_nohand.xml")
    hand = load_model("leap_hand", "right_hand.xml")
    arm.delete(arm.key("home"))
    palm = hand.body("palm_lower")
    palm.quat[:] = [0, 1, 0, 0]
    palm.pos[:] = [0.065, -0.04, 0]
    arm.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm.option.impratio = 10
    arm.attach(hand, prefix="hand/", site=arm.site("attachment_site"))
    world = arm.worldbody
    world.add_light(pos=[0, -1, 2], dir=[0, 0.4, -1])
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                   size=[2, 2, 0.02], rgba=[0.28, 0.33, 0.38, 1])
    obj = world.add_body(name="projectile")
    obj.add_freejoint(name="flight")
    if shape not in SHAPES:
        raise ValueError(f"Unknown object shape: {shape}")
    geom_type, size = SHAPES[shape]
    extra = {}
    if shape == "rock":
        arm.add_mesh(name="rock", uservert=rock_vertices().ravel())
        extra = dict(meshname="rock")
    elif shape.startswith("scan_"):
        arm.add_mesh(name=shape, uservert=scanned_vertices(shape).ravel())
        extra = dict(meshname=shape)
    # One geom named "projectile": the experiments detect contact by this geom id.
    obj.add_geom(name="projectile", type=geom_type, size=size, mass=0.06,
                 friction=[0.8, 0.005, 0.0001], rgba=[1, 0.45, 0.05, 1], **extra)
    model = arm.compile()
    # Observers measure the body origin and treat it as the centre of mass.
    if np.linalg.norm(model.body("projectile").ipos) > 1e-6:
        raise AssertionError("Projectile centre of mass must sit at the body origin")
    return model


# Single-geom objects, 60 g each. The last three have three distinct principal inertias,
# so their free rotation is not a constant-rate spin (Euler's equations).
SHAPES = {
    "ball": (mujoco.mjtGeom.mjGEOM_SPHERE, [0.025, 0, 0]),
    "box": (mujoco.mjtGeom.mjGEOM_BOX, [0.032, 0.021, 0.017]),
    "cylinder": (mujoco.mjtGeom.mjGEOM_CYLINDER, [0.021, 0.042, 0]),     # bottle-like, 84 mm long
    "ellipsoid": (mujoco.mjtGeom.mjGEOM_ELLIPSOID, [0.038, 0.026, 0.018]),
    "rock": (mujoco.mjtGeom.mjGEOM_MESH, [0, 0, 0]),                    # irregular convex mesh
}
# Convex hulls of Google Scanned Objects (CC-BY 4.0), longest side 70 mm, 60 g; see
# scene_setup/scanned_objects/ATTRIBUTION.md and scene_setup/import_scanned.py.
SCANNED_SHAPES = tuple(f"scan_{p.stem}" for p in sorted(SCANNED.glob("*.obj")))
SHAPES.update({name: (mujoco.mjtGeom.mjGEOM_MESH, [0, 0, 0]) for name in SCANNED_SHAPES})


def scanned_vertices(shape):
    """Vertices of a converted scanned object (already centred on the solid hull's centroid)."""
    path = SCANNED / f"{shape.removeprefix('scan_')}.obj"
    rows = [line.split()[1:4] for line in path.read_text(encoding="ascii").splitlines() if line.startswith("v ")]
    return np.array(rows, dtype=float)


def rock_vertices(count=40, seed=7):
    """Fixed irregular convex polytope (about 70 x 50 x 38 mm). MuJoCo collides with the
    convex hull of a mesh and recentres it so its centre of mass is the geom origin."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = np.array([0.035, 0.025, 0.019]) * rng.uniform(0.8, 1.1, size=(count, 1))
    # A lopsided bulge moves the centre of mass and tilts the principal axes.
    bulge = 1 + 0.25 * np.clip(directions @ np.array([0.6, 0.5, 0.6]), 0, None)[:, None]
    points = directions * radii * bulge
    # Shift so the solid hull's centroid is the origin (MuJoCo would otherwise offset the geom).
    hull = ConvexHull(points)
    inside = points[hull.vertices].mean(axis=0)
    tetra = points[hull.simplices] - inside
    volume = np.abs(np.einsum("ij,ij->i", tetra[:, 0], np.cross(tetra[:, 1], tetra[:, 2])))
    centroid = inside + (volume[:, None] * tetra.sum(axis=1) / 4).sum(axis=0) / volume.sum()
    return points - centroid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", choices=list(SHAPES), default="ball")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gust", action="store_true")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    model = build_scene(args.object)
    data = mujoco.MjData(model)
    for i, angle in enumerate(ARM_HOME, 1):
        data.joint(f"joint{i}").qpos[:] = angle
        data.actuator(f"act{i}").ctrl[:] = angle
    mujoco.mj_forward(model, data)
    # Aim the gravity-only trajectory at the open hand at t = 0.35 s.
    target = (data.body("hand/palm_lower").xpos + data.site("hand/tip_2").xpos) / 2
    start = target + [0.50, -0.12, 0.14]
    flight = data.joint("flight")
    flight.qpos[:3] = start
    flight.qvel[:3] = (target - start) / 0.35 - 0.5 * model.opt.gravity * 0.35
    if args.object == "box":
        flight.qvel[3:] = [1, 2, 0.5]
    mujoco.mj_forward(model, data)
    onset = rng.uniform(0.06, 0.15)
    duration = rng.uniform(0.04, 0.10)
    accel = rng.uniform(-2, 2, 3)
    obj = model.body("projectile").id
    if args.gust:
        print(f"Gust: {onset:.3f} s for {duration:.3f} s, acceleration {accel} m/s^2")
    first_contact = None
    def step():
        nonlocal first_contact
        active = args.gust and onset <= data.time < onset + duration
        data.xfrc_applied[obj, :3] = model.body_mass[obj] * accel if active else 0
        mujoco.mj_step(model, data)
        if first_contact is None:
            for contact in data.contact:
                bodies = model.geom_bodyid[[contact.geom1, contact.geom2]]
                if obj in bodies and any((model.body(int(b)).name or "").startswith("hand/") for b in bodies):
                    first_contact = data.time
                    break

    if args.headless:
        while data.time < 1.5:
            step()
    else:
        from mujoco import viewer
        with viewer.launch_passive(model, data) as window:
            window.cam.lookat[:] = [0.45, 0, 0.45]
            window.cam.distance = 1.75
            window.cam.azimuth = 110
            window.cam.elevation = -15
            while window.is_running():
                before = time.monotonic()
                step()
                window.sync()
                time.sleep(max(0, model.opt.timestep - (time.monotonic() - before)))
    print(f"First hand contact (s): {first_contact}; final object position: {flight.qpos[:3]}")


if __name__ == "__main__":
    main()
