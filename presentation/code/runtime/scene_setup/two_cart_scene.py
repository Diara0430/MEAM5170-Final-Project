"""Independent planar carts carrying one xArm/LEAP each, in one physical world."""

from math import sqrt

import mujoco
import numpy as np

from scene_setup.dual_mobile_scene import (ARM_ACTUATORS, ARM_JOINTS, HAND_JOINTS, ArmProjection,
                                          arm_capture_center, arm_name, ball_body_name, ball_geom_name,
                                          ball_joint_name, home_dual_data, launch_ball)
from scene_setup.mobile_scene import BASE_FORCE_N, BASE_JOINTS, BASE_TRAVEL_M, build_mobile_scene
from scene_setup.scene import build_scene_spec


CART_START_HALF_SPAN_M = .75
CART_CLEARANCE_M = .57


def cart_name(index, name):
    return f'cart{index}/{name}'


def cart_positions(data, arm_count=2):
    return np.array([[data.joint(cart_name(index, name)).qpos[0] for name in BASE_JOINTS]
                     for index in range(arm_count)])


def build_two_cart_scene(arm_count=2, ball_count=16):
    """Make separate drive joints and force limits for each complete robot."""
    if arm_count not in (1, 2) or ball_count < 1:
        raise ValueError('The scene needs one or two mobile robots and at least one ball')
    arm_template = build_scene_spec('ball')
    projectile = arm_template.geom('projectile')
    size, mass, friction = projectile.size.copy(), projectile.mass, projectile.friction.copy()
    mounting = arm_template.body('link_base')
    ipos, iquat = mounting.ipos.copy(), mounting.iquat.copy()
    arm_template.delete(arm_template.geom('floor'))
    arm_template.delete(arm_template.body('projectile'))
    for light in tuple(arm_template.lights):
        arm_template.delete(light)

    spec = mujoco.MjSpec()
    spec.copy_during_attach = True
    spec.option.integrator = arm_template.option.integrator
    spec.option.cone = arm_template.option.cone
    spec.option.impratio = arm_template.option.impratio
    spec.option.timestep = arm_template.option.timestep
    spec.option.gravity = arm_template.option.gravity
    world = spec.worldbody
    world.add_light(pos=[0., -1., 2.], dir=[0., .4, -1.])
    world.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3.4, 3.4, .02],
                   rgba=[.28, .33, .38, 1.])

    arm_colors = ([.69, .86, 1., 1.], [1., .83, .59, 1.])
    deck_colors = ([.13, .31, .40, 1.], [.47, .31, .15, 1.])
    root_half = sqrt(.5)
    for index in range(arm_count):
        chassis = world.add_body(name=cart_name(index, 'link_base'), pos=[0., 0., .105], mass=4.5,
                                 ipos=ipos, iquat=iquat, inertia=[.06, .07, .10], explicitinertial=True)
        for short_name, axis in zip(BASE_JOINTS, ([1., 0., 0.], [0., 1., 0.])):
            name = cart_name(index, short_name)
            travel = [-BASE_TRAVEL_M, BASE_TRAVEL_M]
            chassis.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, limited=True,
                              range=travel, damping=8., armature=1.5)
            actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                         ctrllimited=True, ctrlrange=travel, forcelimited=True,
                                         forcerange=[-BASE_FORCE_N, BASE_FORCE_N])
            actuator.set_to_position(kp=2400., kv=260.)
        chassis.add_geom(name=cart_name(index, 'deck'), type=mujoco.mjtGeom.mjGEOM_BOX,
                         pos=[0., 0., -.023], size=[.184, .133, .025], rgba=deck_colors[index],
                         contype=0, conaffinity=0)
        # Reserve a cart-only contact bit. The box bounds the visual wheels and
        # remains independent of the original hand, ball and floor masks.
        chassis.add_geom(name=cart_name(index, 'bumper'), type=mujoco.mjtGeom.mjGEOM_BOX,
                         pos=[0., 0., -.044], size=[.205, .184, .040], rgba=[0., 0., 0., 0.],
                         contype=2, conaffinity=2)
        for side in (-1, 1):
            for axle in (-1, 1):
                chassis.add_geom(name=cart_name(index, f'wheel_{side}_{axle}'),
                                 type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[axle * .123, side * .142, -.060],
                                 quat=[root_half, root_half, 0., 0.], size=[.043, .017, 0.],
                                 rgba=[.07, .09, .12, 1.], contype=0, conaffinity=0)
        arm = arm_template.copy()
        if arm_count == 2:
            arm.material('white').rgba[:] = arm_colors[index]
        seat = chassis.add_frame(name=cart_name(index, 'arm_mount'))
        spec.attach(arm, prefix=arm_name(index, ''), frame=seat)

    palette = ([1., .45, .05, 1.], [.10, .76, .89, 1.], [.91, .43, .64, 1.], [.52, .82, .32, 1.])
    for index in range(ball_count):
        ball = world.add_body(name=ball_body_name(index), pos=[8. + .11 * index, 5., size[0]])
        ball.add_freejoint(name=ball_joint_name(index))
        ball.add_geom(name=ball_geom_name(index), type=mujoco.mjtGeom.mjGEOM_SPHERE,
                      size=size, mass=mass, friction=friction, rgba=palette[index % len(palette)])
    return spec.compile()


def home_two_cart_data(model, posture, *, cart_xy=None):
    """Set the matching home arm posture at each independent world-frame drive pose."""
    arm_count = 2 if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, cart_name(1, 'base_x')) >= 0 else 1
    if cart_xy is None:
        half_span = CART_START_HALF_SPAN_M
        cart_xy = ((0., -half_span), (0., half_span)) if arm_count == 2 else ((0., 0.),)
    cart_xy = np.asarray(cart_xy, dtype=float)
    if cart_xy.shape != (arm_count, 2) or not np.isfinite(cart_xy).all() or np.any(np.abs(cart_xy) > BASE_TRAVEL_M):
        raise ValueError('Each initial cart pose must lie inside the planar slide limits')
    if arm_count == 2 and np.linalg.norm(cart_xy[0] - cart_xy[1]) < CART_CLEARANCE_M:
        raise ValueError('Initial cart poses must have collision clearance')
    data = home_dual_data(model, posture)
    for index, position in enumerate(cart_xy):
        for short_name, value in zip(BASE_JOINTS, position):
            name = cart_name(index, short_name)
            data.joint(name).qpos[:] = value
            data.actuator(name).ctrl[:] = value
    mujoco.mj_forward(model, data)
    return data


class CartArmProjection(ArmProjection):
    """Use the old single-arm proxy and map its drive commands to one cart only."""

    def __init__(self, world_model, index, proxy_model=None):
        self.index = index
        self._world_model = world_model
        self.model = build_mobile_scene() if proxy_model is None else proxy_model
        self.data = mujoco.MjData(self.model)
        self.offset_xy = np.zeros(2)

        base_names = [cart_name(index, joint) for joint in BASE_JOINTS]
        joint_names = (*ARM_JOINTS, *HAND_JOINTS)
        actuator_names = (*ARM_ACTUATORS, *HAND_JOINTS)
        world_joints = [world_model.joint(name) for name in
                        [*base_names, *(arm_name(index, joint) for joint in joint_names)]]
        proxy_joints = [self.model.joint(name) for name in (*BASE_JOINTS, *joint_names)]
        self._world_q = np.array([joint.qposadr[0] for joint in world_joints])
        self._world_v = np.array([joint.dofadr[0] for joint in world_joints])
        self._proxy_q = np.array([joint.qposadr[0] for joint in proxy_joints])
        self._proxy_v = np.array([joint.dofadr[0] for joint in proxy_joints])
        self._world_ctrl = np.array([world_model.actuator(name).id for name in
                                     [*base_names, *(arm_name(index, act) for act in actuator_names)]])
        self._proxy_ctrl = np.array([self.model.actuator(name).id for name in (*BASE_JOINTS, *actuator_names)])
        self._proxy_ball_dof = int(self.model.joint('flight').dofadr[0])

        self.world_base_qadr = self._world_q[:2]
        self.world_base_dofs = self._world_v[:2]
        self.world_base_actuators = self._world_ctrl[:2]
        self.world_base_body_id = world_model.body(cart_name(index, 'link_base')).id
        self.world_base_geom_ids = frozenset(np.flatnonzero(world_model.geom_bodyid == self.world_base_body_id))
        self.world_arm_qadr = self._world_q[2:9]
        self.world_arm_dofs = self._world_v[2:9]
        self.world_arm_actuators = self._world_ctrl[2:9]
        self.world_palm_id = world_model.body(arm_name(index, 'hand/palm_lower')).id
        bodies = [world_model.body(body).name for body in world_model.geom_bodyid]
        self.world_geom_ids = frozenset(i for i, name in enumerate(bodies) if name.startswith(arm_name(index, '')))
        self.world_hand_geoms = frozenset(i for i in self.world_geom_ids if bodies[i].startswith(arm_name(index, 'hand/')))
        self.world_finger_geoms = frozenset(i for i in self.world_hand_geoms
                                           if world_model.geom_bodyid[i] != self.world_palm_id)
