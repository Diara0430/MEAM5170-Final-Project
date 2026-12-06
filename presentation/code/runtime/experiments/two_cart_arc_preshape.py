"""Test a modest camera-gated finger preshape for descending arc catches."""

from dataclasses import replace

import numpy as np

from experiments.two_cart_thumb_pocket import ContactWindowArm


ARC_PRESHAPE_RAD = .38
MIN_LEAD_S = .20
MIN_NORMAL_SPEED_M_S = 3.
MAX_TANGENT_TO_NORMAL = .30


class ArcPreshapeArm(ContactWindowArm):
    """Reduce finger travel for incoming arcs within the existing grasp cone."""

    def assign(self, flight, offer, now):
        super().assign(flight, offer, now)
        if offer.mode != 'arc':
            flight.row.pop('arc_preshape', None)
            return

        _, incoming = flight.track.estimate.at(offer.hit)
        target_rotation = self.mpc.approach.palm_target(self.rotation, incoming)
        normal = target_rotation[:, 2]
        normal_speed = float(incoming @ normal)
        tangential_speed = float(np.linalg.norm(incoming - normal_speed * normal))
        lead = offer.hit - now
        if (lead >= MIN_LEAD_S - 1.e-9 and normal_speed >= MIN_NORMAL_SPEED_M_S
                and tangential_speed <= MAX_TANGENT_TO_NORMAL * normal_speed + 1.e-9):
            # Change the hand's shape only. The original release policy uses a
            # different flag for the existing fast-frontal experiment.
            self.closure.config = replace(self.closure.config, preshape_angle=ARC_PRESHAPE_RAD)
        flight.row['arc_preshape'] = dict(angle_rad=self.closure.config.preshape_angle,
                                          normal_m_s=normal_speed, tangential_m_s=tangential_speed, lead_s=lead)
