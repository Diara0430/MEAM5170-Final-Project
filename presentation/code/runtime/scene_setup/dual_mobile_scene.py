"""One mobile cart and a physical world shared by one or two xArm/LEAP pairs."""

from math import sqrt

import mujoco
import numpy as np

from scene_setup.mobile_scene import BASE_FORCE_N, BASE_JOINTS, BASE_TRAVEL_M, build_mobile_scene
from scene_setup.scene import build_scene_spec


DUAL_ARM_OFFSET_M = .34
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
ARM_ACTUATORS = tuple(f"act{i}" for i in range(1, 8))
HAND_JOINTS = tuple(f"hand/{i}" for i in range(16))
ARM_CAPTURE_OFFSET = np.array([0., -.055, -.08])
PARKED_BALL_QPOS = (4., 4., 4., 1., 0., 0., 0.)


def arm_name(index, name):
    return f"arm{index}/{name}"


def ball_body_name(index):
    return f"ball{index}/projectile"


def ball_joint_name(index):
    return f"ball{index}/flight"


def ball_geom_name(index):
    return ball_body_name(index)


def build_dual_mobile_scene(arm_count=2, ball_count=8):
    """Build a joint scene with one driven carriage and independent free balls."""
    if arm_count not in (1, 2) or ball_count < 1:
        raise ValueError("The mobile scene needs one or two arms and at least one ball")
    arm_template = build_scene_spec("ball")
    projectile = arm_template.geom("projectile")
    radius, mass, friction = projectile.size.copy(), projectile.mass, projectile.friction.copy()
    mounting = arm_template.body("link_base")

    spec = mujoco.MjSpec()
    spec.copy_during_attach = True
    spec.option.integrator = arm_template.option.integrator
    spec.option.cone = arm_template.option.cone
    spec.option.impratio = arm_template.option.impratio
    spec.option.timestep = arm_template.option.timestep
    spec.option.gravity = arm_template.option.gravity
    world = spec.worldbody
    world.add_light(pos=[0., -1., 2.], dir=[0., .4, -1.])
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                   size=[2., 2., .02], rgba=[.28, .33, .38, 1.])
    # At the center mount these additions match the old single-arm carriage's
    # inertial center and axes exactly. The second arm contributes its own mass.
    chassis = world.add_body(name="link_base", pos=[0., 0., .105], mass=4.5,
                             ipos=mounting.ipos, iquat=mounting.iquat,
                             inertia=[.06, .07, .10], explicitinertial=True)
    for name, axis in zip(BASE_JOINTS, ([1., 0., 0.], [0., 1., 0.])):
        travel = [-BASE_TRAVEL_M, BASE_TRAVEL_M]
        chassis.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis,
                          limited=True, range=travel, damping=8., armature=1.5)
        actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                     ctrllimited=True, ctrlrange=travel, forcelimited=True,
                                     forcerange=[-BASE_FORCE_N, BASE_FORCE_N])
        actuator.set_to_position(kp=2400., kv=260.)

    spread = DUAL_ARM_OFFSET_M if arm_count == 2 else 0.
    chassis.add_geom(name="cart_deck", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0., 0., -.023],
                     size=[.184, .133 + spread, .025], rgba=[.13, .31, .40, 1.], contype=0, conaffinity=0)
    root_half = sqrt(.5)
    for side in (-1, 1):
        for axle in (-1, 1):
            chassis.add_geom(name=f"cart_wheel_{side}_{axle}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                             pos=[axle * .123, side * (.142 + spread), -.060],
                             quat=[root_half, root_half, 0., 0.], size=[.043, .017, 0.],
                             rgba=[.07, .09, .12, 1.], contype=0, conaffinity=0)

    arm_template.delete(arm_template.geom("floor"))
    arm_template.delete(arm_template.body("projectile"))
    for light in tuple(arm_template.lights):
        arm_template.delete(light)
    mounts = (-spread, spread) if arm_count == 2 else (0.,)
    colors = ([.69, .86, 1., 1.], [1., .83, .59, 1.])
    for index, offset in enumerate(mounts):
        visual = arm_template.copy()
        if arm_count == 2:
            visual.material("white").rgba[:] = colors[index]
        seat = chassis.add_frame(name=f"arm_mount{index}", pos=[0., offset, 0.])
        spec.attach(visual, prefix=arm_name(index, ""), frame=seat)

    palette = ([1., .45, .05, 1.], [.10, .76, .89, 1.], [.91, .43, .64, 1.], [.52, .82, .32, 1.])
    for index in range(ball_count):
        body = world.add_body(name=ball_body_name(index), pos=[8. + .11 * index, 5., radius[0]])
        body.add_freejoint(name=ball_joint_name(index))
        body.add_geom(name=ball_geom_name(index), type=mujoco.mjtGeom.mjGEOM_SPHERE, size=radius,
                      mass=mass, friction=friction, rgba=palette[index % len(palette)])
    return spec.compile()


def home_dual_data(model, posture):
    """Initialize every mounted arm, and leave unlaunched balls outside the work area."""
    posture = np.asarray(posture, dtype=float)
    if posture.shape != (7,) or not np.isfinite(posture).all():
        raise ValueError("A ready posture must contain seven finite joint angles")
    data = mujoco.MjData(model)
    prefixes = [arm_name(index, "") for index in range(2)
                if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, arm_name(index, "joint1")) >= 0]
    ids, dofs = [], []
    for prefix in prefixes:
        for joint_name, actuator_name, angle in zip(ARM_JOINTS, ARM_ACTUATORS, posture):
            joint = model.joint(prefix + joint_name)
            actuator = model.actuator(prefix + actuator_name)
            data.qpos[joint.qposadr[0]] = data.ctrl[actuator.id] = angle
            ids.append(actuator.id)
            dofs.append(joint.dofadr[0])
    mujoco.mj_forward(model, data)
    data.ctrl[ids] += data.qfrc_bias[dofs] / model.actuator_gainprm[ids, 0]
    mujoco.mj_forward(model, data)
    return data


def launch_ball(model, data, index, position, velocity):
    """Launch only the specified free body, leaving the robot and other balls continuous."""
    name = ball_joint_name(index)
    joint = data.joint(name)
    joint.qpos[:] = [*position, 1., 0., 0., 0.]
    joint.qvel[:] = [*velocity, 0., 0., 0.]
    dof = model.joint(name).dofadr[0]
    data.qacc_warmstart[dof:dof + 6] = 0.


def arm_capture_center(data, index):
    palm = data.body(arm_name(index, "hand/palm_lower"))
    return palm.xpos + palm.xmat.reshape(3, 3) @ ARM_CAPTURE_OFFSET


def build_arm_proxy(world_model):
    """Retain one old arm model and match the physical cart's translating mass."""
    proxy = build_mobile_scene()
    physical_mass = world_model.body_subtreemass[world_model.body("link_base").id]
    base = proxy.body("link_base").id
    extra_mass = physical_mass - proxy.body_subtreemass[base]
    if extra_mass > 1.e-10:
        proxy.body_mass[base] += extra_mass
        mujoco.mj_setConst(proxy, mujoco.MjData(proxy))
    return proxy


class ArmProjection:
    """Map one physical arm to an existing, unmodified arm MPC's model/data names."""

    def __init__(self, world_model, index, proxy_model=None):
        self.index = index
        self._world_model = world_model
        self.model = build_mobile_scene() if proxy_model is None else proxy_model
        self.data = mujoco.MjData(self.model)
        prefix = arm_name(index, "")
        self.offset_xy = world_model.body(prefix + "link_base").pos[:2].copy()

        joint_names = (*BASE_JOINTS, *ARM_JOINTS, *HAND_JOINTS)
        actuator_names = (*BASE_JOINTS, *ARM_ACTUATORS, *HAND_JOINTS)
        world_names = lambda names: [*names[:2], *(prefix + name for name in names[2:])]
        self._world_q = np.array([world_model.joint(name).qposadr[0] for name in world_names(joint_names)])
        self._world_v = np.array([world_model.joint(name).dofadr[0] for name in world_names(joint_names)])
        self._proxy_q = np.array([self.model.joint(name).qposadr[0] for name in joint_names])
        self._proxy_v = np.array([self.model.joint(name).dofadr[0] for name in joint_names])
        self._world_ctrl = np.array([world_model.actuator(name).id for name in world_names(actuator_names)])
        self._proxy_ctrl = np.array([self.model.actuator(name).id for name in actuator_names])
        self._proxy_ball_dof = int(self.model.joint("flight").dofadr[0])

        self.world_arm_qadr = self._world_q[2:9]
        self.world_arm_dofs = self._world_v[2:9]
        self.world_arm_actuators = self._world_ctrl[2:9]
        self.world_palm_id = world_model.body(prefix + "hand/palm_lower").id
        body_names = [world_model.body(body_id).name for body_id in world_model.geom_bodyid]
        self.world_geom_ids = frozenset(i for i, name in enumerate(body_names) if name.startswith(prefix))
        self.world_hand_geoms = frozenset(i for i, name in enumerate(body_names) if name.startswith(prefix + "hand/"))
        self.world_finger_geoms = frozenset(i for i in self.world_hand_geoms if world_model.geom_bodyid[i] != self.world_palm_id)

    def sync(self, world_data, ball_index=None, *, forward=True, observed_ball=None):
        """Copy proprioception and only the caller-selected post-contact or observed ball."""
        if ball_index is not None and observed_ball is not None:
            raise ValueError("Use an observed ball or a post-contact physical ball sample")
        data = self.data
        data.time = world_data.time
        data.qpos[self._proxy_q] = world_data.qpos[self._world_q]
        data.qpos[self._proxy_q[:2]] += self.offset_xy
        data.qvel[self._proxy_v] = world_data.qvel[self._world_v]
        data.qacc_warmstart[self._proxy_v] = world_data.qacc_warmstart[self._world_v]
        data.qfrc_applied[self._proxy_v] = world_data.qfrc_applied[self._world_v]
        data.ctrl[self._proxy_ctrl] = world_data.ctrl[self._world_ctrl]
        data.ctrl[self._proxy_ctrl[:2]] += self.offset_xy

        ball = data.joint("flight")
        ball_warmstart = data.qacc_warmstart[self._proxy_ball_dof:self._proxy_ball_dof + 6]
        ball.qpos[:] = PARKED_BALL_QPOS
        ball.qvel[:] = 0.
        ball_warmstart[:] = 0.
        if ball_index is not None:
            name = ball_joint_name(ball_index)
            source = world_data.joint(name)
            ball.qpos[:] = source.qpos
            ball.qvel[:] = source.qvel
            source_dof = int(self._world_model.joint(name).dofadr[0])
            ball_warmstart[:] = world_data.qacc_warmstart[source_dof:source_dof + 6]
        elif observed_ball is not None:
            position, velocity = observed_ball
            ball.qpos[:3] = position
            ball.qvel[:3] = velocity
        if forward:
            mujoco.mj_forward(self.model, data)
        data.qacc[self._proxy_v] = world_data.qacc[self._world_v]
        return data

    def apply(self, world_data, include_base=False):
        """Transfer arm/hand commands back into the one physical integration step."""
        world_data.ctrl[self._world_ctrl[2:]] = self.data.ctrl[self._proxy_ctrl[2:]]
        world_data.qfrc_applied[self._world_v[2:]] = self.data.qfrc_applied[self._proxy_v[2:]]
        if include_base:
            world_data.ctrl[self._world_ctrl[:2]] = self.data.ctrl[self._proxy_ctrl[:2]] - self.offset_xy
