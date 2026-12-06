"""Test a small thumb-side intercept offset with the existing arc MPC."""

import numpy as np

from experiments.two_cart_arm_continuity import ContinuityArm
from scene_setup.dual_mobile_scene import ball_joint_name


THUMB_POCKET_Y_SHIFT_M = .010
CONTACT_WINDOW_S = .050


class ContactWindowArm(ContinuityArm):
    """Record initial retention in the palm frame after detected contact."""

    def assign(self, flight, offer, now):
        super().assign(flight, offer, now)
        self.first_touch_palm_position = None

    def measure(self, now, collision):
        task = self.task
        super().measure(now, collision)
        if task is None or task.row['contact_s'] is None:
            return
        row = task.row
        elapsed = now - row['contact_s']
        if elapsed > CONTACT_WINDOW_S + 1.e-9:
            return

        hand_geoms = self.view.world_hand_geoms
        touching = not hand_geoms.isdisjoint(self.touched)
        row['contact_touch_steps_first_50ms'] = row.get('contact_touch_steps_first_50ms', 0) + int(touching)
        if self.first_touch_palm_position is None:
            self.first_touch_palm_position = self.ball_in_palm_frame(task.spec.index)
            model = self.world.model
            row['first_contact_bodies'] = sorted({model.body(model.geom_bodyid[geom]).name.split('/', 1)[-1]
                                                  for geom in hand_geoms & self.touched})
        if elapsed >= CONTACT_WINDOW_S - 1.e-9:
            displacement = self.ball_in_palm_frame(task.spec.index) - self.first_touch_palm_position
            row.update(touch_at_50ms=touching, normal_shift_50ms_m=float(displacement[2]),
                       tangential_shift_50ms_m=float(np.linalg.norm(displacement[:2])))

    def ball_in_palm_frame(self, slot):
        data = self.world.data
        palm = data.body(self.view.world_palm_id)
        ball = data.joint(ball_joint_name(slot)).qpos[:3]
        return palm.xmat.reshape(3, 3).T @ (ball - palm.xpos)


class ThumbPocketArm(ContactWindowArm):
    """Ask the same MPC to place a descending ball slightly nearer the thumb."""

    def assign(self, flight, offer, now):
        super().assign(flight, offer, now)
        if offer.mode == 'arc':
            self.mpc.checker.local_capture[1] += THUMB_POCKET_Y_SHIFT_M
            flight.row['thumb_pocket_y_shift_m'] = THUMB_POCKET_Y_SHIFT_M
        else:
            flight.row.pop('thumb_pocket_y_shift_m', None)
