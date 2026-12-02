"""Yaw about the palm normal to bring a cuboid long edge toward the finger axis."""
import numpy as np


def projected_long_edge(home, box_rotation):
    edge = home.T @ box_rotation.as_matrix()[:, 0]
    # Palm +y follows the fingers. A long edge is a line so its sign is arbitrary.
    angle = (np.rad2deg(np.arctan2(-edge[0], edge[1])) + 90.) % 180. - 90.
    return float(angle), float(np.linalg.norm(edge[:2]))


def bounded_edge_yaw(home, box_rotation):
    if box_rotation is None:
        return 0.
    angle, length = projected_long_edge(home, box_rotation)
    return float(np.clip(angle, -6., 6.)) if length > .30 else 0.
