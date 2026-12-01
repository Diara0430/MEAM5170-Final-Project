"""Optional LEAP finger actuator limits closer to the hardware.

The MuJoCo Menagerie LEAP hand used here has position actuators with kp = 20 N m/rad,
critical damping and **no torque limit**, so a finger commanded into the object can press
with hundreds of newtons (``results/hold_motion_force_timeline``). The hardware uses
Dynamixel XC330-M288 servos (stall torque 0.93 N m at 1.8 A, i.e. about 0.52 N m/A) that the
official LEAP API runs under a 300 mA default / ~550 mA maximum current limit, about
0.16-0.29 N m. The official LEAP_Hand_Sim URDF caps every joint at ``effort="0.95"`` and its
task config uses ``pgain: 3, dgain: 0.1``.

``set_finger_actuators`` changes the compiled model in place: ``torque`` sets a symmetric
actuator force limit on all 16 hand actuators; ``kp`` rescales the position gain and keeps
the original damping ratio (kv scales with sqrt(kp)). Hand controllers read gains from the
model, so they see the change.
"""
import numpy as np


def hand_actuators(model):
    return [i for i in range(model.nu) if model.actuator(i).name.startswith("hand/")]


def set_finger_actuators(model, torque=None, kp=None):
    ids = hand_actuators(model)
    if len(ids) != 16:
        raise ValueError("Expected 16 LEAP hand actuators")
    if torque is not None:
        if not (np.isfinite(torque) and torque > 0):
            raise ValueError("torque must be positive")
        model.actuator_forcelimited[ids] = 1
        model.actuator_forcerange[ids] = [-torque, torque]
    if kp is not None:
        if not (np.isfinite(kp) and kp > 0):
            raise ValueError("kp must be positive")
        old = model.actuator_gainprm[ids, 0].copy()
        scale = kp / old
        model.actuator_gainprm[ids, 0] = kp
        model.actuator_biasprm[ids, 1] = -kp
        model.actuator_biasprm[ids, 2] *= np.sqrt(scale)
    return model


def set_contact_timeconst(model, timeconst):
    """Stiffen object-hand contacts by setting solref[0] (time constant) on the projectile and
    every hand geom (MuJoCo mixes the two geoms' solref; setting both makes the value exact).

    The default 0.02 s lets a 3-4 m/s impact embed the object 5-20 mm into the hand meshes,
    where it stays wedged with hundreds of newtons of opposing penalty force. MuJoCo needs
    the time constant to be at least twice the 2 ms timestep, so 0.004 s is the stiffest
    admissible value.
    """
    if not (np.isfinite(timeconst) and timeconst >= 2*model.opt.timestep - 1e-12):
        raise ValueError("timeconst must be at least twice the timestep")
    ids = [g for g in range(model.ngeom)
           if model.body(model.geom_bodyid[g]).name.startswith("hand/") or model.geom(g).name == "projectile"]
    model.geom_solref[ids, 0] = timeconst
    return model


FINGERTIPS = ("hand/fingertip", "hand/fingertip_2", "hand/fingertip_3", "hand/thumb_fingertip")
PALM = ("hand/palm_lower",)
ROOTS = ("hand/mcp_joint", "hand/mcp_joint_2", "hand/mcp_joint_3", "hand/pip_4")
GLOVE = PALM + ROOTS + FINGERTIPS + ("hand/pip", "hand/pip_2", "hand/pip_3", "hand/dip", "hand/dip_2",
                                      "hand/dip_3", "hand/thumb_pip", "hand/thumb_dip")


def set_hand_padding(model, pad_bodies, pad_timeconst=.02, rigid_timeconst=.004):
    """Soft pads on ``pad_bodies`` and stiff contact on every other hand link.

    The LEAP hand has a hard printed palm and soft rubber fingertips (Shaw et al., RSS 2023);
    a palm pad is the proposed modification. The object's ``solmix`` is set near zero so that
    each object-hand contact takes exactly the hand geom's time constant (MuJoCo mixes solref
    with solmix weights); the object-floor contact keeps the floor's default value.
    """
    for value in (pad_timeconst, rigid_timeconst):
        if not (np.isfinite(value) and value >= 2*model.opt.timestep - 1e-12):
            raise ValueError("time constants must be at least twice the timestep")
    names = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
    unknown = set(pad_bodies) - set(names)
    if unknown:
        raise ValueError(f"Unknown pad bodies: {sorted(unknown)}")
    for g, name in enumerate(names):
        if name.startswith("hand/"):
            model.geom_solref[g, 0] = pad_timeconst if name in pad_bodies else rigid_timeconst
    model.geom_solmix[model.geom("projectile").id] = 1e-6
    return model
