"""Optional flat-ended and rounded projectiles for observed catch experiments."""

from dataclasses import dataclass

import mujoco
import numpy as np

from scene_setup.scene import build_scene_spec


@dataclass(frozen=True)
class RoundObject:
    geom_type: mujoco.mjtGeom
    radius_m: float
    half_length_m: float
    color: tuple[float, float, float, float]
    mass_kg: float = .060

    @property
    def length_m(self):
        rounded_end_m = self.radius_m if self.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.
        return 2. * (self.half_length_m + rounded_end_m)

    def support(self, axis, direction):
        """Distance from center to supporting plane along a unit direction."""
        axial = min(1., abs(float(axis @ direction)))
        radial = (1. if self.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE
                  else np.sqrt(1. - axial**2))
        return float(self.radius_m * radial + self.half_length_m * axial)


ROUND_OBJECTS = {
    'can': RoundObject(mujoco.mjtGeom.mjGEOM_CYLINDER, .0225, .031, (.95, .29, .16, 1.)),
    'capsule': RoundObject(mujoco.mjtGeom.mjGEOM_CAPSULE, .021, .014, (.32, .78, .50, 1.)),
}


def build_round_scene(name):
    """Preserve the arm, fixtures and contact settings with a different solid geometry."""
    shape = ROUND_OBJECTS[name]
    spec = build_scene_spec('ball')
    projectile = spec.geom('projectile')
    projectile.type = shape.geom_type
    projectile.size[:] = [shape.radius_m, shape.half_length_m, 0.]
    projectile.mass = shape.mass_kg
    projectile.rgba[:] = shape.color
    return spec.compile()
