"""Post-catch palm tilt from measured in-hand drift (ball-on-plate feedback).

Of the 98 ``support`` catches that touched the hand but were not held, 40 fail after 400 ms
without ever reaching the floor: the object creeps 25-50 mm across the palm, or the fingers
briefly unload while it moves. A static gravity-wrench score chooses tilts that do not reduce
this motion (``results/hold_live_pilot``). Here the palm instead tilts by feedback on the
measured motion, as in ball-on-plate balancing and rolling-contact stabilisation
(Ryu, Ruggiero & Lynch; Woodruff & Lynch, *Robotic Contact Juggling*, LQR about a nominal
rolling motion): the tangential component of gravity in the palm frame is commanded to point
back towards where the object was when the hold began,

    u = sat(kp * e + kd * de/dt),   g_palm,desired = g_palm,0 - [u, 0]

with ``e`` the palm-plane displacement of the object centre. The palm rotation that turns the
current palm-frame gravity ``a`` into the desired ``b`` is ``delta = b x a`` (small angle); the
palm capture point is held still. Damped least squares maps the palm twist to joint velocity,
which is rate limited (``speed``, ``acceleration``) and integrated into the arm reference that
the nominal deadline filter tracks. No learning is used.
"""
import mujoco
import numpy as np

from controllers.deadline_arm_filter import DeadlineArmFilter


class _HeldReference:
    def __init__(self, q, v, a):
        self.q, self.v, self.a = q, v, a

    def reference(self, t):
        return self.q, self.v, self.a


class PalmBalanceFilter(DeadlineArmFilter):
    def __init__(self, model, observer, enabled, fast=False, refine=False, *, start_s=.30,
                 kp=7., kd=1.5, max_tilt_deg=8., rotation_gain=5., position_gain=5.,
                 speed=.5, acceleration=2., damping=.02, velocity_tau=.02, shadow=False):
        super().__init__(model, observer, enabled, fast=fast, refine=refine)
        values = (start_s, kp, kd, max_tilt_deg, rotation_gain, position_gain, speed, acceleration,
                  damping, velocity_tau)
        if not np.isfinite(values).all() or min(values) < 0 or speed <= 0 or acceleration <= 0:
            raise ValueError("Balance parameters must be finite and non-negative")
        if not 0 < max_tilt_deg < 45:
            raise ValueError("max_tilt_deg must be in (0, 45)")
        if acceleration > self.config.acceleration:
            raise ValueError("Balance acceleration must respect the filter bound")
        self.start_s, self.tilt_kp, self.tilt_kd = start_s, kp, kd
        self.max_u = np.sin(np.deg2rad(max_tilt_deg))
        self.rotation_gain, self.position_gain = rotation_gain, position_gain
        self.speed, self.acceleration, self.damping = speed, acceleration, damping
        self.velocity_tau, self.shadow = velocity_tau, shadow
        self.palm = model.body("hand/palm_lower").id
        self.local_capture = np.array([0., -.055, -.08])
        self.gravity = model.opt.gravity / np.linalg.norm(model.opt.gravity)
        self.first = None
        self.accepted = False
        self.state = None
        self.jp = np.empty((3, model.nv))
        self.jr = np.empty((3, model.nv))
        self.active_steps = 0
        self.max_command_tilt_deg = 0.
        self.max_palm_tilt_deg = 0.
        self.max_error_mm = 0.

    def bind_hand_context(self, control, nominal, close, first, accepted, braking, pending):
        self.first, self.accepted = first, accepted

    def _measure(self, data):
        palm = data.body(self.palm)
        rotation = palm.xmat.reshape(3, 3)
        relative = rotation.T @ (data.body("projectile").xpos - palm.xpos)
        return rotation, palm.xpos + rotation @ self.local_capture, relative

    def balance_reference(self, data, plan, t):
        dt = self.model.opt.timestep
        rotation, capture, relative = self._measure(data)
        if self.state is None:
            q, v, _ = plan.reference(t)
            self.state = dict(q=np.array(q, float), v=np.array(v, float), capture=capture.copy(),
                              origin=relative.copy(), g0=rotation.T @ self.gravity,
                              previous=relative.copy(), rate=np.zeros(3))
        s = self.state
        s["rate"] += dt / (self.velocity_tau + dt) * ((relative - s["previous"]) / dt - s["rate"])
        s["previous"] = relative.copy()
        error = relative - s["origin"]
        u = self.tilt_kp * error[:2] + self.tilt_kd * s["rate"][:2]
        norm = np.linalg.norm(u)
        if norm > self.max_u:
            u *= self.max_u / norm
        desired = s["g0"] - np.r_[u, 0.]
        desired /= np.linalg.norm(desired)
        current = rotation.T @ self.gravity
        delta = np.cross(desired, current)                      # palm-frame rotation, small angle
        omega = rotation @ (self.rotation_gain * delta)
        linear = self.position_gain * (s["capture"] - capture)
        mujoco.mj_jac(self.model, data, self.jp, self.jr, capture, self.palm)
        jac = np.vstack([self.jp[:, self.dofs], self.jr[:, self.dofs]])
        twist = np.r_[linear, omega]
        wanted = jac.T @ np.linalg.solve(jac @ jac.T + self.damping**2 * np.eye(6), twist)
        accel = np.clip((wanted - s["v"]) / dt, -self.acceleration, self.acceleration)
        v = np.clip(s["v"] + accel * dt, -self.speed, self.speed)
        accel = (v - s["v"]) / dt
        s["v"] = v
        s["q"] = s["q"] + v * dt
        self.active_steps += 1
        self.max_command_tilt_deg = max(self.max_command_tilt_deg, float(np.rad2deg(np.arcsin(min(norm, self.max_u)))))
        self.max_palm_tilt_deg = max(self.max_palm_tilt_deg, float(np.rad2deg(np.arccos(np.clip(current @ s["g0"], -1., 1.)))))
        self.max_error_mm = max(self.max_error_mm, 1000 * float(np.linalg.norm(error[:2])))
        return _HeldReference(s["q"].copy(), v.copy(), accel)

    def command(self, data, plan, t):
        if self.first is not None and self.accepted and t >= self.first + self.start_s - 1e-10:
            balanced = self.balance_reference(data, plan, t)
            if not self.shadow:
                plan = balanced
        return super().command(data, plan, t)

    def summary(self):
        return dict(balance_steps=self.active_steps, balance_max_command_tilt_deg=self.max_command_tilt_deg,
                    balance_max_palm_tilt_deg=self.max_palm_tilt_deg, balance_max_error_mm=self.max_error_mm)
