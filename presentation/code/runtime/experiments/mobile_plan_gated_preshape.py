"""Pair moderate mobile catches from exact launch-boundary snapshots."""

import argparse
import contextlib
from functools import partial
from hashlib import sha256
import io
import json
from pathlib import Path

import mujoco
import numpy as np

from controllers.release_reset import ReleaseReset
from experiments.continuous_front_catch import CadenceViolation, run_observed_sequence
from experiments.fast_retention_catch import FastPreshape, GATE_M_S, MobileCaptureTrace, PRESHAPE_RAD
from experiments.learned_velocity_match import ROOT
from experiments.mixed_mobile_observed_catch import MixedBase, MixedCatchMPC, prepare_sequence, short_launch
from experiments.single_arm_mobile_release import RELEASE_DELAYS_S, ReleaseTrace
from experiments.single_arm_paired_validation import CAMERA_LATENCY_S, PERIODS, fresh_tape
from experiments.speed_range_catch import FLAT, RISE, ROUTE, SPEED_GROUPS, varied_front
from experiments.wide_observed_catch import READY_POSTURE, launch_conditions


STARTING_SEEDS = tuple(range(13641, 13653))
POLICIES = ('original', 'plan_gated')
FAMILIES = ((1, 'horizontal'), (1, 'rising'), (2, 'horizontal'), (2, 'rising'))
LEAD_IN_SHOTS = len(ROUTE)
PERIOD_S = PERIODS['mobile']
RELEASE_AFTER_S = 1.88
MIN_SPEED_M_S = 1.45
MIN_PLAN_LEAD_S = .100
RAMP_S = .120
EPS = 1.e-8


def preshape_ramp(age):
    """Quintic increment with zero endpoint velocity and acceleration."""
    phase = min(max(age / RAMP_S, 0.), 1.)
    position = phase**3 * (10. - 15. * phase + 6. * phase**2)
    velocity = 30. * phase**2 * (1. - phase)**2 / RAMP_S
    return position, velocity


def native_state(model, data):
    kind = mujoco.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mujoco.mj_stateSize(model, kind))
    mujoco.mj_getState(model, data, values, kind)
    return values


def digest(values):
    return sha256(np.asarray(values, dtype=np.float64).tobytes()).hexdigest()


def cue_reason(mode, speed, lead, observation_ok):
    if mode != 'front' or not observation_ok:
        return 'no_confirmed_front'
    if speed is None or not MIN_SPEED_M_S <= speed < GATE_M_S:
        return 'outside_moderate_speed'
    return 'eligible' if lead >= MIN_PLAN_LEAD_S - EPS else 'insufficient_plan_lead'


class FirstAppliedPlan:
    def __init__(self):
        self.record = None

    def note(self, model, data, base, observer, plan, now):
        if self.record is not None:
            return
        estimate = observer.estimate
        frames = tuple(observer.frames)
        observed = (estimate is not None and len(frames) >= 4 and estimate.time <= now + EPS
                    and frames[-1][0] + observer.latency_s <= now + EPS)
        speed = base.observed_horizontal_speed
        lead = plan.intercept_time - now
        self.record = dict(applied_s=now, intercept_s=plan.intercept_time, lead_s=lead,
                           observed_front_speed_m_s=speed, mode=base.mode, delivered_frames=len(frames),
                           eligibility=cue_reason(base.mode, speed, lead, observed),
                           pre_cue_state_sha256=digest(native_state(model, data)),
                           delivered_frames_sha256=digest([np.r_[stamp, point] for stamp, point in frames]),
                           first_reference_sha256=digest(np.r_[plan.observation_time, plan.intercept_time,
                               plan.point, plan.palm_rotation.ravel(), plan.q0, plan.v0, plan.first, plan.second]))


class PlanGatedMPC(MixedCatchMPC):
    def __init__(self, model, data, *args, cue, **kwargs):
        super().__init__(model, data, *args, **kwargs)
        self.cue = cue
        self._audit_data = data

    def on_applied(self, plan, now):
        super().on_applied(plan, now)
        self.cue.note(self.model, self._audit_data, self.base, self.observer, plan, now)


class PlanGatedPreshape(MobileCaptureTrace):
    def __init__(self, model, hand, *, base, cue, enabled):
        super().__init__(model, hand, base=base, speed_gate=GATE_M_S)
        self.cue = cue
        self.enabled = enabled
        self.first_increment_s = None
        self.last_reference = None
        self.last_increment = 0.

    def prepare(self, model, data, now, nominal):
        super().prepare(model, data, now, nominal)
        event = self.cue.record
        increment = 0.
        if event is not None and event['eligibility'] == 'eligible':
            position, velocity = preshape_ramp(float(data.time) - event['applied_s'])
            extra = PRESHAPE_RAD - self.config.preshape_angle
            if self.enabled and position > 0.:
                increment = extra * position
                if self.first_increment_s is None:
                    self.first_increment_s = float(data.time)
                fingers = self.middle[:3]
                self.shape[fingers] += increment
                self.shape_velocity[fingers] += extra * velocity
                data.ctrl[self.ids[:3]] = np.clip(self.shape[fingers],
                    self.hand.limits[fingers, 0], self.hand.limits[fingers, 1])
        self.last_reference = self.shape[self.middle[:3]].tolist()
        self.last_increment = increment

    def summary(self):
        return dict(**super().summary(), first_plan=self.cue.record,
                    first_positive_increment_s=self.first_increment_s,
                    last_preshape_reference_rad=self.last_reference,
                    last_added_angle_rad=self.last_increment)


def scheduled(seed, index):
    lead, _ = fresh_tape('mobile', seed, maximum=LEAD_IN_SHOTS)
    cases = []
    for column in range(3):
        band, direction = FAMILIES[(index + column) % len(FAMILIES)]
        rng = np.random.default_rng(np.random.SeedSequence([seed, column, 837]))
        speed = rng.uniform(*SPEED_GROUPS[band])
        rising = direction == 'rising'
        _, launch = varied_front(RISE if rising else FLAT, speed, rising, rng)
        trial_seed = int(np.random.SeedSequence([seed, column, 916]).generate_state(1)[0])
        cases.append(dict(band=band, direction=direction, launcher=launch, camera_seed=trial_seed))
    return lead, cases


def release_options(model, root_options, base):
    trace = ReleaseTrace(model, base, period=PERIOD_S)
    return dict(root_options, base_controller=base, release_reset=ReleaseReset(model, READY_POSTURE),
                early_release_motion=(RELEASE_DELAYS_S['mobile_release'], trace.attempt))


def run_sequence(model, data, launches, options, planner, seed, first_shot=0):
    with contextlib.redirect_stdout(io.StringIO()):
        return run_observed_sequence(model, data, launches, trial_options=options, release_after=RELEASE_AFTER_S,
            planner_type=planner, seed=seed, period=PERIOD_S, carry_previous_ball=True, first_shot=first_shot)['results']


def boundary_reason(data, rows):
    if len(rows) != LEAD_IN_SHOTS or abs(data.time - LEAD_IN_SHOTS * PERIOD_S) > EPS:
        return 'incomplete_shared_lead_in'
    if data.joint('previous_flight').qpos[2] > .065:
        return 'inactive_ball_above_floor'
    previous = rows[-1]
    if previous['hand_contact_at_interval_end']:
        return 'previous_ball_still_in_hand'
    if (not previous['floor_before_next'] and data.joint('flight').qpos[2] > .08
            and not previous['detached_before_next']):
        return 'previous_ball_not_released'
    return None


def simulate_pair(model, snapshot, root_options, stock_planner, case, order, state_sha):
    launch = short_launch(model, case['launcher'])
    rows = {}
    for policy in order:
        data = mujoco.MjData(model)
        mujoco.mj_copyData(data, model, snapshot)
        if digest(native_state(model, data)) != state_sha:
            raise ValueError('The native branch did not preserve the complete starting state')
        base = MixedBase(model, root_options['intercept_origin'])
        cue = FirstAppliedPlan()
        hands = []

        def hand_factory(model, hand):
            controller = PlanGatedPreshape(model, hand, base=base, cue=cue, enabled=policy == 'plan_gated')
            hands.append(controller)
            return controller

        options = release_options(model, root_options, base)
        options['hand_controller_factory'] = hand_factory
        planner = partial(PlanGatedMPC, **dict(stock_planner.keywords, base=base, cue=cue))
        row, = run_sequence(model, data, [launch], options, planner, case['camera_seed'], LEAD_IN_SHOTS)
        row['preshape_trace'] = hands[0].summary()
        audit_branch(row, policy)
        rows[policy] = row
    first, second = [rows[policy]['preshape_trace']['first_plan'] for policy in POLICIES]
    if first is None or second is None:
        match = 'no_plans' if first is second else 'one_plan'
    else:
        match = 'exact_first_plan' if first == second else 'different_first_plan'
    return dict(order=order, first_plan_match=match, **rows)


def audit_branch(row, policy, *, expected_launch_s=LEAD_IN_SHOTS * PERIOD_S):
    trace = row['preshape_trace']
    cue = trace['first_plan']
    first = trace['first_positive_increment_s']
    if abs(row['launch_s'] - expected_launch_s) > EPS:
        raise ValueError('The paired front shot missed its inherited launch cadence')
    if ((cue is None) != (row['plan_s'] is None) or cue is not None and (
            abs(cue['applied_s'] - row['plan_s']) > EPS or row['forecast_s'] is None
            or row['first_prediction_frames'] != 4
            or row['last_observation_s'] + CAMERA_LATENCY_S > cue['applied_s'] + EPS)):
        raise ValueError('The preshape cue must come from the first applied observed MPC plan')
    if first is not None and (policy != 'plan_gated' or cue is None or cue['eligibility'] != 'eligible'
            or first <= cue['applied_s'] or row['contact_s'] is not None and first > row['contact_s'] + EPS
            or 'retention_preshape_angle_rad' in row):
        raise ValueError('A moderate hand increment escaped the plan-only gate or activated release reset')


def run_start(seed, index):
    lead, cases = scheduled(seed, index)
    model, snapshot, root_options, planner = prepare_sequence()
    base = root_options['base_controller']
    options = release_options(model, root_options, base)
    options['hand_controller_factory'] = partial(FastPreshape, base=base)
    launches = [short_launch(model, spec) if kind == 'short'
                else launch_conditions(model, root_options['intercept_origin'], spec) for kind, spec in lead]
    try:
        common_rows = run_sequence(model, snapshot, launches, options, planner, seed)
        blocked = boundary_reason(snapshot, common_rows)
    except CadenceViolation as error:
        common_rows, blocked = error.completed, str(error)
    result = dict(seed=seed, lead_in=lead, shared_rows=common_rows, missing_reason=blocked, cases=cases)
    if blocked is None:
        state_sha = digest(native_state(model, snapshot))
        result['shared_launch_state_sha256'] = state_sha
        for column, case in enumerate(cases):
            order = POLICIES if (index + column) % 2 == 0 else POLICIES[::-1]
            case.update(simulate_pair(model, snapshot, root_options, planner, case, order, state_sha))
    return result


def summarize(starts):
    scheduled_cases = [case for start in starts for case in start['cases']]
    completed = [case for case in scheduled_cases if 'first_plan_match' in case]

    def counts(cases):
        sides = {}
        for policy in POLICIES:
            rows = [case[policy] for case in cases]
            trace = [row['preshape_trace'] for row in rows]
            sides[policy] = dict(applied_plan=sum(row['plans'] > 0 for row in rows),
                                 touched=sum(row['contact_s'] is not None for row in rows),
                                 held=sum(row['held'] for row in rows), qualified=sum(row['qualified'] for row in rows),
                                 confirmed_opposition=sum(t['first_opposition_after_touch_s'] is not None for t in trace),
                                 applied_increment=sum(t['first_positive_increment_s'] is not None for t in trace))
        return dict(pairs=len(cases), **sides)

    return dict(scheduled=len(scheduled_cases), missing=len(scheduled_cases) - len(completed),
                all_completed=counts(completed),
                both_plans=counts([case for case in completed
                                   if case['first_plan_match'] in ('exact_first_plan', 'different_first_plan')]),
                exact_pre_cue=counts([case for case in completed if case['first_plan_match'] == 'exact_first_plan']),
                exact_eligible_pre_cue=counts([case for case in completed if case['first_plan_match'] == 'exact_first_plan'
                    and case['original']['preshape_trace']['first_plan']['eligibility'] == 'eligible']),
                by_direction_and_speed=[dict(direction=direction, speed_band_m_s=SPEED_GROUPS[band],
                    scheduled=sum(case['band'] == band and case['direction'] == direction for case in scheduled_cases),
                    **counts([case for case in completed if case['band'] == band and case['direction'] == direction]))
                    for band, direction in FAMILIES])


def validate(output, limit):
    settings = dict(seeds=list(STARTING_SEEDS), lead_in_shots=LEAD_IN_SHOTS, front_cases_per_start=3,
                    period_s=PERIOD_S, release_policy='mobile_release', planning_deadlines='live',
                    min_gate_speed_m_s=MIN_SPEED_M_S, exclusive_max_gate_speed_m_s=GATE_M_S,
                    minimum_applied_plan_lead_s=MIN_PLAN_LEAD_S, ramp_s=RAMP_S, strong_angle_rad=PRESHAPE_RAD)
    report = json.loads(output.read_text(encoding='utf-8')) if output.exists() else dict(settings=settings, starts=[])
    start = len(report['starts'])
    if settings != report['settings'] or [item['seed'] for item in report['starts']] != list(STARTING_SEEDS[:start]):
        raise ValueError('Checkpoint does not match this frozen mobile preshape pilot')
    end = len(STARTING_SEEDS) if limit is None else min(start + limit, len(STARTING_SEEDS))
    for index in range(start, end):
        report['starts'].append(run_start(STARTING_SEEDS[index], index))
        report['summary'] = summarize(report['starts'])
        report['complete'] = len(report['starts']) == len(STARTING_SEEDS)
        pending = output.with_suffix(output.suffix + '.tmp')
        pending.write_text(json.dumps(report, allow_nan=False), encoding='utf-8')
        pending.replace(output)
        print(STARTING_SEEDS[index], report['summary']['all_completed'],
              report['starts'][-1]['missing_reason'], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'mobile_plan_gated_preshape.json')
    parser.add_argument('--starts-this-run', type=int)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.starts_this_run is not None and args.starts_this_run < 1:
        parser.error('--starts-this-run must be positive')
    if args.plan_only:
        for index, seed in enumerate(STARTING_SEEDS):
            _, cases = scheduled(seed, index)
            print(seed, [(case['direction'], round(case['launcher'][2], 3), case['camera_seed']) for case in cases])
        return
    validate(args.output, args.starts_this_run)


if __name__ == '__main__':
    main()
