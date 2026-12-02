"""Experimental early release tip and physical hand-detachment telemetry."""

import numpy as np
from scipy.interpolate import BPoly, PPoly

from controllers.follow_through import StopReference


PERIOD_S = 2.5
ADAPTIVE_POLICIES = ('mobile_release_adaptive_shadow', 'mobile_release_adaptive')
RELEASE_DELAYS_S = {'mobile_release': .080, 'mobile_release_40ms': .040,
                    'mobile_release_shadow': .080, **dict.fromkeys(ADAPTIVE_POLICIES, .080)}
TIP_DURATION_S = .62
MIN_ADAPTIVE_TIP_DURATION_S = .52
STOCK_TIP_DURATION_S = .66
DETACH_CONFIRM_S = .040
TIP_RAD = .24
EPS = 1.e-8


def reference_extrema(curve, duration):
    """Exact component-wise position, velocity and acceleration extrema."""
    coefficients = PPoly.from_bernstein_basis(curve).c[:, 0, :].T
    bounds = []
    for order in range(3):
        lower, upper = [], []
        for joint in coefficients:
            polynomial = np.polyder(joint, order)
            roots = np.roots(np.polyder(polynomial))
            real = roots.real[(np.abs(roots.imag) <= EPS) & (roots.real > 0.) & (roots.real < duration)]
            values = np.polyval(polynomial, np.r_[0., real, duration])
            lower.append(float(values.min()))
            upper.append(float(values.max()))
        bounds.append((np.asarray(lower), np.asarray(upper)))
    return bounds


def early_tip(data, now, next_launch, checker, *, adaptive=False):
    available = next_launch - now - .012
    shortest = MIN_ADAPTIVE_TIP_DURATION_S if adaptive else TIP_DURATION_S
    if available < shortest - EPS:
        return None, 'insufficient_time'
    duration = min(TIP_DURATION_S, available) if adaptive else TIP_DURATION_S
    # Holding angle / time² fixed preserves the rest-to-rest acceleration scale.
    angle = TIP_RAD * (duration / TIP_DURATION_S) ** 2
    q = data.qpos[checker.qadr].copy()
    v = data.qvel[checker.dofs].copy()
    target = q.copy()
    target[5] = min(q[5] + angle, checker.upper[5] - .010)
    if target[5] <= q[5] + EPS:
        return None, 'wrist_range'
    zero = np.zeros(7)
    curve = BPoly.from_derivatives([0., duration], [[q, v, zero], [target, zero, zero]])
    position, velocity, acceleration = reference_extrema(curve, duration)
    if (np.any(position[0] < checker.lower - EPS) or np.any(position[1] > checker.upper + EPS)
            or np.max(np.abs(velocity)) > .95 or np.max(np.abs(acceleration)) > 3.75):
        return None, 'joint_envelope'
    return StopReference(now, duration, curve, curve.derivative(), curve.derivative(2)), 'applied'


class ReleaseTrace:
    """Read physical hand contact after opening without feeding it to the planner."""

    def __init__(self, model, base, *, shadow=False, period=PERIOD_S, adaptive=False):
        self.base = base
        self.shadow = shadow
        self.period = period
        self.adaptive = adaptive
        self.timestep = model.opt.timestep
        self.projectile = model.geom('projectile').id
        self.q6 = model.joint('joint6').qposadr[0]
        self.hand = {}
        for geom, body in enumerate(model.geom_bodyid):
            name = model.body(body).name or ''
            if name.startswith('hand/'):
                self.hand[geom] = name.removeprefix('hand/')
        self.samples = {}
        self.early_checks = {}
        self.phase_acceleration = {}

    def slot(self, now):
        return int((now + EPS) // self.period)

    def attempt(self, model, data, now, next_launch, checker):
        if self.base.mode == 'arc':
            plan, reason = early_tip(data, now, next_launch, checker, adaptive=self.adaptive)
            duration = None if plan is None else plan.duration
            shortened = plan is not None and duration < TIP_DURATION_S - EPS
            withhold = self.shadow and (not self.adaptive or shortened)
            if withhold and plan is not None:
                reason = 'adaptive_shadow_feasible' if self.adaptive else 'shadow_feasible'
            self.early_checks[self.slot(now)] = dict(time_s=now, result=reason,
                                                    planned_duration_s=duration, shortened=shortened)
            return None if withhold else plan
        return None

    def sample(self, model, data):
        now = float(data.time)
        slot = self.slot(now)
        if now - slot * self.period < .75 - EPS:
            return
        contacts = set()
        for contact in data.contact:
            if contact.geom1 == self.projectile and contact.geom2 in self.hand:
                contacts.add(self.hand[contact.geom2])
            elif contact.geom2 == self.projectile and contact.geom1 in self.hand:
                contacts.add(self.hand[contact.geom1])
        self.samples.setdefault(slot, []).append((now, tuple(sorted(contacts)), float(data.qpos[self.q6])))

    def measure_acceleration(self, now, releasing, acceleration):
        phases = self.phase_acceleration.setdefault(self.slot(now), {})
        name = 'release_to_next_launch' if releasing else 'before_opening'
        peak = phases.setdefault(name, dict(samples=0, peak_rad_s2=0., joint=None, time_s=None))
        peak['samples'] += 1
        joint = int(np.argmax(acceleration))
        if peak['joint'] is None or acceleration[joint] > peak['peak_rad_s2']:
            peak.update(peak_rad_s2=float(acceleration[joint]), joint=joint + 1, time_s=now)

    def annotate(self, rows):
        for index, row in enumerate(rows):
            release = row['release_s']
            boundary = row['launch_s'] + self.period
            samples = [(stamp, contact, q) for stamp, contact, q in self.samples.get(index, ())
                       if stamp >= release - EPS]
            last_q = samples[-1][2] if samples else None
            at_boundary = bool(row['hand_contact_at_interval_end'])
            final_contact = (samples[-1][1] if samples and samples[-1][1] else ('hand',)) if at_boundary else ()
            contacts = [(stamp, parts) for stamp, parts, _ in samples]
            contacts.append((boundary, final_contact))
            transitions = [dict(time_s=stamp, hand_parts=list(parts)) for i, (stamp, parts) in enumerate(contacts)
                           if i == 0 or parts != contacts[i - 1][1]]
            last_touch = max((i for i, (_, parts) in enumerate(contacts) if parts), default=-1)
            cleared = contacts[last_touch + 1][0] if last_touch + 1 < len(contacts) else None
            detach = cleared if cleared is not None and cleared <= boundary - DETACH_CONFIRM_S + EPS else None
            check = self.early_checks.get(index)
            early = check is not None and check['result'] == 'applied'
            start = row.get('release_tip_start_s')
            duration = check['planned_duration_s'] if early else STOCK_TIP_DURATION_S
            acceleration = self.phase_acceleration[index]
            if (sum(phase['samples'] for phase in acceleration.values()) != round(self.period / self.timestep)
                    or abs(max(phase['peak_rad_s2'] for phase in acceleration.values()) - row['peak_accel']) > EPS):
                raise ValueError('Per-phase acceleration must partition the full physics interval')
            row['release_trace'] = dict(tactile_transitions=transitions, touched_at_boundary=at_boundary,
                first_sustained_no_hand_contact_s=detach, q6_rad_before_boundary=last_q,
                early_tactile_check=check, tip=('early' if early else 'stock') if start is not None else None,
                tip_started_s=start, tip_planned_end_s=None if start is None else start + duration,
                physical_acceleration_by_phase=acceleration)
