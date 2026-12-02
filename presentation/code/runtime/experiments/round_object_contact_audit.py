"""Record physical onset geometry after the controller has issued its command."""

import mujoco
import numpy as np


class RoundContactAudit:
    """An offline diagnostic. The pre-step copy never reaches the controller."""

    def __init__(self, model):
        self.probe = mujoco.MjData(model)
        self.object_geom = model.geom('projectile').id
        self.object_body = model.body('projectile').id
        self.palm_body = model.body('hand/palm_lower').id
        self.wrist_dof = int(model.joint('joint6').dofadr[0])
        self.hand_names = {g: model.body(body).name for g, body in enumerate(model.geom_bodyid)
                           if model.body(body).name.startswith('hand/')}
        self.ball_jacobian = np.empty((3, model.nv))
        self.hand_jacobian = np.empty((3, model.nv))
        self.wrench = np.empty(6)
        self.start = None
        self.result = None

    def remember(self, model, data):
        if self.result is None:
            self.probe.qpos[:] = data.qpos
            self.probe.qvel[:] = data.qvel
            self.start = float(data.time)

    def record(self, model, data, info):
        onset = info['first_contact_s']
        if onset is None or self.result is not None:
            return
        if self.start is None or abs(self.start - onset) > 1.e-8:
            raise ValueError('Onset audit is missing the matching pre-step state')
        probe = self.probe
        mujoco.mj_kinematics(model, probe)
        mujoco.mj_comPos(model, probe)
        palm = probe.body(self.palm_body)
        rotation = palm.xmat.reshape(3, 3)
        body = probe.body(self.object_body)
        body_rotation = body.xmat.reshape(3, 3)
        axis = body_rotation[:, 2]
        contacts = []
        for index, contact in enumerate(data.contact):
            if self.object_geom not in (contact.geom1, contact.geom2):
                continue
            second = contact.geom2 == self.object_geom
            hand_geom = contact.geom1 if second else contact.geom2
            if hand_geom not in self.hand_names:
                continue
            normal = contact.frame[:3] if second else -contact.frame[:3]
            mujoco.mj_jac(model, probe, self.ball_jacobian, None, contact.pos, self.object_body)
            mujoco.mj_jac(model, probe, self.hand_jacobian, None, contact.pos, model.geom_bodyid[hand_geom])
            velocity = (self.ball_jacobian - self.hand_jacobian) @ probe.qvel
            normal_speed = float(velocity @ normal)
            tangent_speed = float(np.linalg.norm(velocity - normal_speed * normal))
            force = 0.
            if contact.efc_address >= 0:
                mujoco.mj_contactForce(model, data, index, self.wrench)
                force = max(0., float(self.wrench[0]))
            wrist_lever = -float(self.hand_jacobian[:, self.wrist_dof] @ normal)
            contacts.append(dict(hand_body=self.hand_names[hand_geom],
                                 point_palm_m=(rotation.T @ (contact.pos - palm.xpos)).tolist(),
                                 point_object_m=(body_rotation.T @ (contact.pos - body.xpos)).tolist(),
                                 normal_palm=(rotation.T @ normal).tolist(),
                                 normal_closing_m_s=-normal_speed, tangential_m_s=tangent_speed,
                                 normal_force_n=force, j6_normal_lever_m=wrist_lever,
                                 j6_normal_torque_nm=force * wrist_lever))
        if not contacts:
            raise ValueError('Onset audit found no hand contact at tactile onset')
        palm_normal = rotation[:, 2]
        angle = np.arccos(np.clip(abs(axis @ palm_normal), 0., 1.))
        self.result = dict(time_s=float(onset), axis_to_palm_normal_deg=float(np.rad2deg(angle)),
                           ball_center_palm_m=(rotation.T @ (body.xpos - palm.xpos)).tolist(),
                           j6_pre_step_rad_s=float(probe.qvel[self.wrist_dof]), contacts=contacts,
                           j6_normal_torque_nm=sum(row['j6_normal_torque_nm'] for row in contacts))
