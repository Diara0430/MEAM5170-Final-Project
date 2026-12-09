"""Transforms for observations and future intercepts on a moving robot base.

Flight fitting should happen in an inertial world frame: fitting a ballistic model
directly to positions expressed in an accelerating cart frame is incorrect.
"""
import numpy as np


def to_world(point_base, base_position, base_rotation):
    """Transform a point measured at the time-stamped base pose into world coordinates."""
    return np.asarray(base_position) + np.asarray(base_rotation).reshape(3, 3) @ np.asarray(point_base)


def to_base(point_world, base_position, base_rotation):
    """Express a world point in a specified current or predicted base pose."""
    return np.asarray(base_rotation).reshape(3, 3).T @ (np.asarray(point_world) - np.asarray(base_position))
