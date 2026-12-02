"""Ball catching scene with a force-limited planar carriage under the xArm."""
from math import sqrt

import mujoco

from scene_setup.scene import add_previous_projectile, build_scene_spec


BASE_JOINTS = ("base_x", "base_y")
BASE_TRAVEL_M = 1.65
BASE_FORCE_N = 190.


def build_mobile_scene(*, previous_ball=False):
    spec = build_scene_spec("ball")
    base = spec.body("link_base")
    base.pos[2] += .105
    base.mass += 4.5
    base.inertia[:] += [.06, .07, .10]

    for name, axis in zip(BASE_JOINTS, ([1., 0., 0.], [0., 1., 0.])):
        travel = [-BASE_TRAVEL_M, BASE_TRAVEL_M]
        force = [-BASE_FORCE_N, BASE_FORCE_N]
        base.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, limited=True,
                       range=travel, damping=8., armature=1.5)
        actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                     ctrllimited=True, ctrlrange=travel, forcelimited=True, forcerange=force)
        actuator.set_to_position(kp=2400., kv=260.)

    # Slides represent omnidirectional drive. The wheels illustrate the carriage
    # without adding incompatible rolling constraints to the two slide degrees of freedom.
    base.add_geom(name="cart_deck", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0., 0., -.023],
                  size=[.184, .133, .025], rgba=[.13, .31, .40, 1.], contype=0, conaffinity=0)
    q = sqrt(.5)
    for side in (-1, 1):
        for axle in (-1, 1):
            base.add_geom(name=f"cart_wheel_{side}_{axle}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          pos=[axle * .123, side * .142, -.060], quat=[q, q, 0., 0.],
                          size=[.043, .017, 0.], rgba=[.07, .09, .12, 1.], contype=0, conaffinity=0)
    if previous_ball:
        add_previous_projectile(spec)
    return spec.compile()
