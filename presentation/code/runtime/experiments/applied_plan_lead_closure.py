"""Pair observation-gated early finger closure on three fixed-arm solid shapes."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from controllers.catching_mpc import AccelerationReference
from controllers.catch_approach import CatchApproach
from controllers.contact_closure import ContactClosure
from controllers.lock_timing import TimingMPC
from controllers.sphere_cage import SphereCageClosure
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.rolling_reach import compare
from experiments.round_object_catch import AccelerationPhases, RoundObserver, launch_attitude
from experiments.shape_catch import BoxObserver, box_launch
from experiments.single_arm_evidence_audit import cluster_interval
from scene_setup.round_objects import build_round_scene
from scene_setup.scene import build_scene


UPSTREAM = '41e2bb1894df4364366cec627246ff02d7a0167f'
LEAD_S = .115
MAX_FIT_AGE_S = .025
MAX_FORECAST_SHIFT_M = .012
EPS = 1.e-8
MODES = ('stock', 'shadow', 'lead115')
MATERIALS = ('native', 'glove20', 'glove10', 'tips20')
SHAPES = ('box', 'can', 'capsule')
COHORTS = {
    'pilot': ((20901, 20902), (0, 3)),
    'transfer': (tuple(range(21001, 21009)), (0, 1, 2, 3)),
    'can_holdout': (tuple(range(21041, 21057)), (0, 1, 2, 3)),
    'development': (tuple(range(20911, 20919)), tuple(range(8))),
    'confirmation': (tuple(range(20931, 20947)), tuple(range(8))),
}
FINGERTIPS = frozenset(('hand/fingertip', 'hand/fingertip_2', 'hand/fingertip_3', 'hand/thumb_fingertip'))


def digest(*arrays):
    return sha256(np.concatenate([np.ravel(a).astype('<f8', copy=False) for a in arrays]).tobytes()).hexdigest()


def material_signature(model):
    return digest(model.geom_solref, model.geom_solmix, model.geom_solimp, model.geom_friction,
                  model.geom_priority, model.geom_contype, model.geom_conaffinity,
                  model.geom_size, model.actuator_gainprm, model.actuator_forcerange,
                  model.jnt_actfrcrange)


def configure_material(model, material):
    """Match the upstream hand/link time constants and projectile mixing."""
    if material not in MATERIALS:
        raise ValueError(f'Unknown material {material!r}')
    ref_before = model.geom_solref.copy()
    mix_before = model.geom_solmix.copy()
    projectile = model.geom('projectile').id
    hand_ids = [i for i, body in enumerate(model.geom_bodyid) if model.body(body).name.startswith('hand/')]
    collision_ids = [i for i in hand_ids if model.geom_contype[i] or model.geom_conaffinity[i]]
    names = {i: model.body(model.geom_bodyid[i]).name for i in hand_ids}
    if len(collision_ids) != 17 or set(names.values()) != {names[i] for i in collision_ids}:
        raise ValueError('This material mask expects the original 17 hand links')
    if not FINGERTIPS <= set(names.values()) or model.npair or np.any(
            model.geom_priority[collision_ids] != model.geom_priority[projectile]):
        raise ValueError('Unexpected fingertip mask, priority or explicit contact pair')
    if material != 'native':
        soft = FINGERTIPS if material == 'tips20' else set(names.values())
        padded_time = .010 if material == 'glove10' else .020
        for i in hand_ids:
            model.geom_solref[i, 0] = padded_time if names[i] in soft else .004
        model.geom_solmix[projectile] = 1.e-6
    changed_ref = set(np.flatnonzero(np.any(model.geom_solref != ref_before, axis=1)))
    changed_mix = set(np.flatnonzero(model.geom_solmix != mix_before))
    if not changed_ref <= set(hand_ids) or not changed_mix <= {projectile} or not np.array_equal(
            model.geom_solref[:, 1], ref_before[:, 1]):
        raise ValueError('The material changed fields outside the upstream numeric mask')
    effective = {}
    for i in collision_ids:
        hand_mix, object_mix = model.geom_solmix[[i, projectile]]
        effective[names[i]] = float(np.average(model.geom_solref[[i, projectile], 0],
                                             weights=(hand_mix, object_mix)))
    return dict(mode=material, geom_ref_changes=len(changed_ref), projectile_solmix=float(model.geom_solmix[projectile]),
                effective_time_constants_s=effective,
                signature=material_signature(model))


class PalmTactileSupport(ContactClosure):
    """Use solved tactile normals and a robot-frame reference point for opposition."""

    def observe(self, model, data):
        self.loaded.clear()
        center = capture_center(data)
        loaded = []
        wrench = np.empty(6)
        for i, contact in enumerate(data.contact):
            if self.projectile not in (contact.geom1, contact.geom2) or contact.efc_address < 0:
                continue
            object_second = contact.geom2 == self.projectile
            group = self.group.get(contact.geom1 if object_second else contact.geom2)
            if group is None:
                continue
            mujoco.mj_contactForce(model, data, i, wrench)
            if wrench[0] < .02:
                continue
            self.loaded.add(group)
            normal = contact.frame[:3].copy() if object_second else -contact.frame[:3]
            loaded.append((group, contact.pos - center, normal))
        opposed = any(a != b and ra @ rb < 0. and na @ nb < -.5
                      for (a, ra, na), (b, rb, nb) in combinations(loaded, 2))
        self.opposed_time = self.opposed_time + self.dt if opposed else 0.
        self.holding = self.opposed_time + 1.e-12 >= .006


class ObservedCage(SphereCageClosure):
    """Share the no-oracle contact feedback and the same cage in all modes."""

    def __init__(self, model, hand):
        super().__init__(model, hand)
        self.support = PalmTactileSupport(model, hand)
        self.blocked_truth_ik_requests = 0

    def plan(self, model, data):
        self.blocked_truth_ik_requests += 1
        return None, {}


@dataclass
class ArrivalEvidence:
    intercept_s: float
    point_m: np.ndarray
    estimate_s: float
    last_frame_s: float
    reference_sha256: str
    applied_s: float | None = None


class ArrivalCue:
    use_visual_crossing = False

    def __init__(self):
        self.observer = None
        self.latest = None
        self.applied_terminals = 0
        self.decisions = Counter()

    def eligible(self, now, step, nominal=None):
        offer = self.latest
        if offer is None:
            return None
        until = offer.intercept_s - now
        if until > LEAD_S + EPS:
            return None
        if until < LEAD_S - step - EPS:
            self.decisions['late_window'] += 1
            return None
        camera = self.observer
        est = camera.estimate
        if est is None or not 0. <= now - est.time + EPS <= MAX_FIT_AGE_S + EPS:
            self.decisions['missing_or_stale_fit'] += 1
            return None
        stamps = [float(t) for t, _ in camera.frames]
        if len(stamps) < camera.min_frames or stamps[-1] + camera.latency_s > now + EPS:
            self.decisions['insufficient_delivered_frames'] += 1
            return None
        point, velocity = est.at(offer.intercept_s)
        gap = float(np.linalg.norm(offer.point_m - point))
        if not np.isfinite(gap) or gap > MAX_FORECAST_SHIFT_M or velocity[2] >= 0.:
            self.decisions['reforecast_disagrees'] += 1
            return None
        if not offer.estimate_s <= offer.applied_s + EPS <= now + EPS:
            raise ValueError('The hand gate received an observation or applied plan from the future')
        self.decisions['eligible_tick'] += 1
        return dict(
            cue_s=now, intended_intercept_s=offer.intercept_s, nominal_lead_s=until,
            applied_s=offer.applied_s, applied_reference_sha256=offer.reference_sha256,
            plan_estimate_s=offer.estimate_s, plan_last_capture_s=offer.last_frame_s,
            trigger_estimate_s=float(est.time), trigger_last_capture_s=stamps[-1],
            trigger_delivered_frames=len(stamps), trigger_forecast_shift_m=gap,
            delivered_input_sha256=digest(np.asarray([np.r_[t, p] for t, p in camera.frames])),
        )


class VisualCrossingCue(ArrivalCue):
    """Group LeadClosure trigger on the rolling, already delivered camera crossing."""
    use_visual_crossing = True

    def eligible(self, now, step, nominal):
        if nominal is None or now < nominal - LEAD_S - 1.e-10:
            return None
        camera = self.observer
        est = camera.estimate
        if est is None or len(camera.frames) < camera.min_frames:
            raise ValueError('A visual crossing was handed to the fingers before the first fit')
        last_frame = camera.frames[-1][0]
        if est.time > now + EPS or last_frame + camera.latency_s > now + EPS:
            raise ValueError('Undelivered visual observation in the closure cue')
        self.decisions['eligible_tick'] += 1
        return dict(cue_s=now, intended_intercept_s=nominal, nominal_lead_s=nominal-now,
                    trigger_estimate_s=est.time, trigger_last_capture_s=last_frame,
                    trigger_delivered_frames=len(camera.frames),
                    delivered_input_sha256=digest(np.asarray([np.r_[t, p] for t, p in camera.frames])))


class TerminalCueMPC(TimingMPC):
    def __init__(self, *args, cue, **kwargs):
        super().__init__(*args, **kwargs)
        self.cue = cue
        self.cue.observer = self.observer
        self.offer = None

    def solve(self, data, p, v, now, previous, durations=None):
        start = perf_counter()
        plan, info = super().solve(data, p, v, now, previous, durations=durations)
        self.offer = None
        est = self.observer.estimate
        if isinstance(plan, AccelerationReference) and plan.incoming_speed > 0.:
            frame_stamp = float(self.observer.frames[-1][0])
            if est.time > now + EPS or frame_stamp + self.observer.latency_s > now + EPS:
                raise ValueError('The planned hand cue used an undelivered camera measurement')
            expected, _ = est.at(plan.intercept_time)
            if np.linalg.norm(plan.point - expected) <= EPS:
                evidence = ArrivalEvidence(float(plan.intercept_time), plan.point.copy(), float(est.time), frame_stamp,
                                           digest(plan.point, plan.palm_rotation, plan.q0, plan.v0,
                                                  plan.first, plan.second))
                self.offer = plan, evidence
        info['wall_s'] = perf_counter() - start
        return plan, info

    def on_applied(self, plan, now):
        super().on_applied(plan, now)
        if self.offer is not None and plan is self.offer[0]:
            if abs(plan.observation_time - now) > EPS:
                raise ValueError('A terminal hand cue was published outside the native 20 ms application tick')
            self.cue.latest = self.offer[1]
            self.cue.latest.applied_s = now
            self.cue.applied_terminals += 1


class AppliedPlanLeadClosure:
    def __init__(self, model, hand, cue, mode):
        self.ids = np.asarray(hand.ids)
        self.cue, self.mode = cue, mode
        self.baseline = ObservedCage(model, hand)
        self.alternate = None if mode == 'stock' else ObservedCage(model, hand)
        self.virtual_start = None
        self.start_attempt = None
        self.first_issued = None
        self.first_contact_end_s = None
        self.first_opposed_end_s = None
        self.first_loaded_groups = None
        self.first_posttouch_elapsed_s = None
        self.expected_issue = None
        self.max_hand_wall_s = 0.
        self.overrun_steps = 0
        self.lead_steps = 0
        self.shadow_lead_steps = 0

    def apply(self, data, start, prior_ctrl, baseline_ctrl, alternate_ctrl, tentative):
        delta = float(np.max(np.abs(alternate_ctrl - baseline_ctrl))) if self.alternate is not None else 0.
        elapsed = perf_counter() - start
        self.max_hand_wall_s = max(self.max_hand_wall_s, elapsed)
        overrun = elapsed > self.baseline.support.dt
        self.overrun_steps += int(overrun)
        if tentative is not None:
            self.start_attempt = dict(tentative, wall_ms=1000. * elapsed, on_time=not overrun,
                                      max_proposed_delta_rad=delta)
            if not overrun:
                self.virtual_start = float(data.time)
        if self.virtual_start is None or self.mode != 'lead115':
            data.ctrl[self.ids] = baseline_ctrl
        elif overrun:
            data.ctrl[self.ids] = prior_ctrl
        else:
            data.ctrl[self.ids] = alternate_ctrl
            if self.first_issued is None and delta > 1.e-12 and self.first_contact_end_s is None:
                self.expected_issue = (float(data.time), alternate_ctrl.copy(), delta)
        if self.virtual_start is not None and self.first_contact_end_s is None and not overrun:
            self.shadow_lead_steps += 1
            self.lead_steps += int(self.mode == 'lead115' and delta > 1.e-12)

    def prepare(self, model, data, now, nominal):
        # This entry point receives the stock camera crossing only for the stock
        # preshape. An early full closure can start solely from the applied cue.
        start = perf_counter()
        prior = data.ctrl[self.ids].copy()
        tentative = (self.cue.eligible(now, model.opt.timestep, nominal)
                     if self.alternate is not None and self.start_attempt is None else None)
        if tentative is not None:
            # The pre-touch data are the native robot-only view. No projectile state
            # or pending camera samples enter either this signature or the trigger.
            tentative['pregate_robot_sha256'] = digest(data.qpos, data.qvel, prior)
        self.baseline.prepare(model, data, now, nominal)
        standard = data.ctrl[self.ids].copy()
        if self.alternate is not None:
            data.ctrl[self.ids] = prior
            # The upstream visual policy rechecks the crossing after every new fit.
            # A receding estimate may briefly return to preshape without resetting the clock.
            visual_open = (self.cue.use_visual_crossing
                           and (nominal is None or now < nominal - LEAD_S - 1.e-10))
            if self.virtual_start is not None and not visual_open:
                self.alternate.command(model, data, now - self.virtual_start)
            elif tentative is not None:
                self.alternate.command(model, data, 0.)
            else:
                self.alternate.prepare(model, data, now, nominal)
        self.apply(data, start, prior, standard, data.ctrl[self.ids].copy(), tentative)

    def observe(self, model, data, velocity=None):
        self.baseline.observe(model, data, velocity=velocity)
        if self.alternate is not None:
            self.alternate.observe(model, data, velocity=velocity)
        stamp = float(data.time)
        if self.first_contact_end_s is None:
            self.first_contact_end_s = stamp
            self.first_loaded_groups = sorted(self.baseline.support.loaded)
        if self.first_opposed_end_s is None and self.baseline.support.holding:
            self.first_opposed_end_s = stamp

    def command(self, model, data, elapsed):
        start = perf_counter()
        prior = data.ctrl[self.ids].copy()
        self.baseline.command(model, data, elapsed)
        standard = data.ctrl[self.ids].copy()
        if self.alternate is not None:
            data.ctrl[self.ids] = prior
            closure_elapsed = elapsed if self.virtual_start is None else float(data.time) - self.virtual_start
            if self.first_posttouch_elapsed_s is None:
                self.first_posttouch_elapsed_s = closure_elapsed
            self.alternate.command(model, data, closure_elapsed)
        self.apply(data, start, prior, standard, data.ctrl[self.ids].copy(), None)

    def record_issued(self, model, data):
        if self.expected_issue is None:
            return
        stamp, command, delta = self.expected_issue
        self.expected_issue = None
        if abs(data.time - stamp) > EPS or not np.array_equal(data.ctrl[self.ids], command):
            raise ValueError('The experimental lead actuator command did not reach the physical plant')
        self.first_issued = dict(time_s=stamp, max_abs_delta_rad=delta)

    def summary(self, row):
        touch = row['first_contact_s']
        if self.lead_steps and self.first_issued is None:
            raise ValueError('Lead steps were logged without a changed physical hand command')
        if self.virtual_start is not None and self.first_posttouch_elapsed_s is not None and (
                self.first_posttouch_elapsed_s <= 0.):
            raise ValueError('Early closure clock restarted on contact')
        return dict(
            applied_terminals=self.cue.applied_terminals, gate_tick_counts=dict(self.cue.decisions),
            cue=self.start_attempt, active_early_steps=self.lead_steps, evaluated_early_steps=self.shadow_lead_steps,
            first_changed_hand_command=self.first_issued, hand_wall_max_ms=self.max_hand_wall_s * 1000.,
            hand_deadline_misses=self.overrun_steps, onset_loaded_groups=self.first_loaded_groups,
            first_opposed_after_touch_s=None if self.first_opposed_end_s is None else self.first_opposed_end_s - touch,
            lead_vs_actual_touch_s=None if touch is None or self.first_issued is None else touch - self.first_issued['time_s'],
            first_posttouch_alternate_elapsed_s=self.first_posttouch_elapsed_s,
            blocked_stock_late_truth_ik_requests=self.baseline.blocked_truth_ik_requests,
        )


def fixture_for(model, name, seed, case):
    data = initial(model)
    center = capture_center(data)
    _, p, v, duration, _, _ = next(throw for throw in throws(center, model.opt.gravity, seed) if throw[0] == case)
    if name == 'box':
        quaternion, omega = box_launch(seed, case)
        attitude = 'free_rotation'
    else:
        palm = data.body('hand/palm_lower').xmat.reshape(3, 3)
        attitude, _, quaternion, omega = launch_attitude(seed, case, duration, palm)
    return p, v, quaternion, omega, attitude


def run_throw(model, name, seed, case, fixture, mode, profile, cue_source='applied'):
    p, v, quaternion, omega, attitude = fixture
    cue = VisualCrossingCue() if cue_source == 'visual' else ArrivalCue()
    hand = None
    phases = AccelerationPhases()

    def sensor(*args, **kwargs):
        if name == 'box':
            return BoxObserver(*args, use_pose=True, **kwargs)
        return RoundObserver(*args, use_axis=True, **kwargs)

    def planner(*args, **kwargs):
        return TerminalCueMPC(*args, cue=cue, **kwargs)

    def hand_factory(m, actuators):
        nonlocal hand
        hand = AppliedPlanLeadClosure(m, actuators, cue, mode)
        return hand

    def record(m, d, info, _, tracker):
        phases.record(m, d, info, tracker)

    def verify_action(m, d):
        hand.record_issued(m, d)

    options = dict(launch_rotation=(quaternion, omega), hand_controller_factory=hand_factory,
                   pre_step_observer=verify_action, approach=CatchApproach(fraction=.30))
    row = compare(model, seed, case, p, v, profile, 'track_reserve', False, sensor_type=sensor,
                  planner_type=planner, record_frame=record, trial_options=options)
    return dict(
        row, object=name, mode=mode, attitude=attitude, launcher=[np.asarray(x).tolist() for x in (p, v, quaternion, omega)],
        contact_acceleration=phases.checked_peaks(row), precontact_j6_rad_s=phases.precontact_j6_rad_s,
        closure=hand.summary(row),
    )


def summarize(pairs):
    table = {}
    for name in sorted({pair['object'] for pair in pairs}):
        subsets = [pair for pair in pairs if pair['object'] == name]
        stats = {}
        for mode in MODES:
            rows = [pair['trials'][mode] for pair in subsets]
            stats[mode] = dict(trials=len(rows), held=sum(r['held'] for r in rows),
                               qualified=sum(r['qualified'] for r in rows), physical_touch=sum(r['contacted'] for r in rows),
                               native_mpc_overruns=sum(r['qp_overruns'] for r in rows),
                               native_arm_deadline_misses=sum(r['deadline_misses'] for r in rows),
                               hand_deadline_misses=sum(r['closure']['hand_deadline_misses'] for r in rows),
                               actual_early_cues=sum(r['closure']['first_changed_hand_command'] is not None for r in rows),
                               on_time_virtual_cues=sum(bool((r['closure']['cue'] or {}).get('on_time')) for r in rows))
        exact = []
        for pair in subsets:
            trials = pair['trials']
            if not all(r['launcher'] == trials['stock']['launcher'] for r in trials.values()):
                raise ValueError('A physical launch diverged within a paired condition')
            sh, ac = (trials[m]['closure'] for m in ('shadow', 'lead115'))
            if sh['cue'] and ac['cue'] and ac['first_changed_hand_command'] and sh['cue']['on_time'] and all(
                    sh['cue'].get(k) == ac['cue'].get(k) for k in ('cue_s', 'applied_s', 'pregate_robot_sha256',
                            'intended_intercept_s', 'applied_reference_sha256', 'delivered_input_sha256')):
                exact.append(pair)
        stats['strictly_matched_active_cues'] = len(exact)
        blocks = [[p for p in subsets if p['seed'] == seed] for seed in sorted({p['seed'] for p in subsets})]
        for metric in ('held', 'qualified'):
            for baseline in ('stock', 'shadow'):
                key = f'{metric}_lead115_vs_{baseline}'

                def effect(p):
                    return int(p['trials']['lead115'][metric]) - int(p['trials'][baseline][metric])

                changes = [effect(p) for p in subsets]
                interval = None if len(blocks) < 2 else cluster_interval(
                    blocks, lambda block: 100. * sum(effect(p) for p in block), len)
                stats[key] = dict(gains=changes.count(1), losses=changes.count(-1),
                                  paired_throws=len(changes), seed_cluster_95_pp=interval)
        table[name] = stats
    return table


def checkpoint(path, report):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=COHORTS, default='pilot')
    parser.add_argument('--shapes', choices=SHAPES, nargs='+', default=list(SHAPES))
    parser.add_argument('--material', choices=MATERIALS, default='glove20')
    parser.add_argument('--profile', choices=('normal', 'noisy'), default='noisy')
    parser.add_argument('--cue-source', choices=('applied', 'visual'), default='applied',
                        help='Trigger off an applied MPC terminal or the group rolling visual-crossing rule.')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--pairs-this-run', type=int)
    parser.add_argument('--plan-only', action='store_true', help='Compile shapes and print the frozen launch/mask audit only')
    args = parser.parse_args()
    if len(set(args.shapes)) != len(args.shapes) or (args.pairs_this_run is not None and args.pairs_this_run < 1):
        parser.error('Use unique shapes and a positive checkpoint pair limit')
    if args.cohort == 'can_holdout' and (args.shapes != ['can'] or args.cue_source != 'visual'
                                        or args.material != 'glove20' or args.profile != 'noisy'):
        parser.error('The can-only holdout is frozen at the visual 115 ms cue, full-hand 20 ms and noisy observations')
    if not args.plan_only and args.output is None:
        parser.error('Pass --output for physical results')
    seeds, cases = COHORTS[args.cohort]
    models = {name: (build_scene('box') if name == 'box' else build_round_scene(name)) for name in args.shapes}
    materials = {name: configure_material(model, args.material) for name, model in models.items()}
    schedule = [(name, seed, case) for seed in seeds for case in cases for name in args.shapes]
    settings = dict(cohort=args.cohort, seeds=list(seeds), cases=list(cases), profile=args.profile,
                    mode_order=list(MODES), upstream_commit=UPSTREAM, requested_lead_s=LEAD_S,
                    max_current_fit_age_s=MAX_FIT_AGE_S, max_same_time_reforecast_gap_m=MAX_FORECAST_SHIFT_M,
                    materials=materials, timing='Native measured 20 ms MPC and 2 ms arm tracker. Separate real hand timing.',
                    baseline='Shared tactile palm reference and late geometry-IK disabled. Timing-only compare.',
                    perception='Simulated delayed/noisy center and pose/axis samples. No true launch timing enters any branch.',
                    scope='Independent throws with continuous hand clock across touch; not a sequence of launches.')
    if args.cue_source == 'visual':
        settings.update(cue_source='upstream rolling visual crossing, evaluated at each physical hand step',
                        max_current_fit_age_s=None, max_same_time_reforecast_gap_m=None)
    if args.plan_only:
        print(json.dumps(dict(settings=settings, pairs=len(schedule),
                              mode_execution_count=len(schedule) * len(MODES)), indent=2))
        return
    report = json.loads(args.output.read_text(encoding='utf-8')) if args.output.exists() else dict(
        settings=settings, pairs=[], complete=False)
    pairs = report['pairs']
    if report['settings'] != settings or [(p['object'], p['seed'], p['case']) for p in pairs] != schedule[:len(pairs)]:
        raise ValueError('The report does not match the frozen experiment schedule')
    limit = len(schedule) if args.pairs_this_run is None else len(pairs) + args.pairs_this_run
    for name, seed, case in schedule[len(pairs):limit]:
        fixture = fixture_for(models[name], name, seed, case)
        offset = (seed + case + SHAPES.index(name)) % len(MODES)
        order = MODES[offset:] + MODES[:offset]
        trials = {mode: run_throw(models[name], name, seed, case, fixture, mode, args.profile, args.cue_source)
                  for mode in order}
        if material_signature(models[name]) != materials[name]['signature']:
            raise ValueError('A physical rollout mutated the paired material settings')
        pairs.append(dict(object=name, seed=seed, case=case, order=list(order), trials=trials))
        report.update(complete=len(pairs) == len(schedule), summary=summarize(pairs))
        checkpoint(args.output, report)
        print(name, seed, case, {mode: (row['held'], row['qualified'], row['closure']['active_early_steps'])
                                for mode, row in trials.items()}, flush=True)


if __name__ == '__main__':
    main()
