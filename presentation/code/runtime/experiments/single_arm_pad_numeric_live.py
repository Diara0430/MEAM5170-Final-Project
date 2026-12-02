"""Compare local MuJoCo finger stiffness and damping in continuous single-arm catching."""

import argparse
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from experiments import continuous_front_catch as sequence
from experiments import contact_preview
from experiments import fixed_heading_ready as ready
from experiments import fixed_preshape_tactile_confirmation as fixed
from experiments import mobile_plan_gated_confirmation as mobile
from experiments import mobile_plan_gated_preshape as mobile_core
from experiments.fixed_heading_generalization import angle_band, plan
from experiments.hand_material_parameters import configure
from experiments.mobile_preshape_transfer import confirmation_tape
from experiments.single_arm_evidence_audit import cluster_interval, rows_pair
from experiments.single_arm_paired_validation import summarize


RUNS = Path(__file__).resolve().parents[1] / 'runs'
BASE = 'full20'
MODES = (BASE, 'finger_k75', 'finger_b125', 'finger_k75_b125')
POSTER_MODES = (BASE, 'finger_k75')
FACTORS = dict(zip(MODES, ((1., 1.), (.75, 1.), (1., 1.25), (.75, 1.25)), strict=True))
CONTRASTS = {'stiffness': (-.5, .5, -.5, .5), 'damping': (-.5, -.5, .5, .5),
             'interaction': (1., -1., -1., 1.)}
COHORTS = {
    'fixed': {'development': tuple(range(18111, 18119)), 'confirmation': tuple(range(18131, 18147)),
              'poster_replication': tuple(range(23141, 23157))},
    'mobile': {'development': tuple(range(18211, 18219)), 'confirmation': tuple(range(18231, 18247)),
               'poster_replication': tuple(range(23101, 23117))},
}
PERIODS = {'fixed': fixed.PERIOD_S, 'mobile': mobile_core.PERIOD_S}
EPS = 1e-8
ACCEL_LIMIT = 4.
EARLY_S = .020
IMPACT_S = .100
SLIP_LOAD_MIN_N = .020


def manifest_sha256(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def model_sha256(model):
    packed = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, packed)
    return sha256(packed).hexdigest()


def surface_type(name):
    if name == 'hand/palm_lower':
        return 'palm'
    return 'tip' if 'fingertip' in name else 'finger'


def material_profile(model, mode):
    original = model.geom_solref.copy()
    native_sha = model_sha256(model)
    hand = configure(model, mode)
    configured = model.geom_solref.copy()
    changed = set(np.flatnonzero(np.any(original != configured, axis=1)))
    fingers = {geom for geom, body in hand.items() if surface_type(body) != 'palm'}
    if changed != (set() if mode == BASE else fingers) or len(fingers) != 16:
        raise ValueError('The material contrast escaped its frozen finger collision mask')
    model.geom_solref[:] = original
    try:
        if model_sha256(model) != native_sha:
            raise ValueError('An additional physical model parameter changed')
    finally:
        model.geom_solref[:] = configured
    profile = dict(native_model_sha256=native_sha, configured_model_sha256=model_sha256(model),
                   target_k_multiplier=FACTORS[mode][0], target_b_multiplier=FACTORS[mode][1],
                   surfaces=[dict(geom_id=geom, body=body, surface=surface_type(body),
                                  geom_solref=model.geom_solref[geom].tolist()) for geom, body in sorted(hand.items())],
                   projectile_geom_solref=model.geom_solref[model.geom('projectile').id].tolist(),
                   timestep_s=float(model.opt.timestep), mujoco_version=mujoco.mj_versionString())
    return hand, profile


class ImpactProbe:
    """Capture solved contacts from the active sphere without feeding the controller."""

    def __init__(self, model, hand):
        self.hand = hand
        self.ball = model.geom('projectile').id
        self.ball_body = int(model.geom_bodyid[self.ball])
        self.dt = float(model.opt.timestep)
        self.onset = None
        self.last_s = None
        self.last_acceleration = None
        self.pre_window = deque(maxlen=round(EARLY_S / self.dt) + 1)
        self.pre_peaks = None
        self.touch_acceleration = None
        self.early_peaks = None
        self.early_steps_over_j6 = 0
        self.wrench = np.empty(6)
        self.ball_jacobian = np.empty((3, model.nv))
        self.hand_jacobian = np.empty_like(self.ball_jacobian)
        self.touch_geoms = set()
        self.touch_loaded_geoms = set()
        self.groups = {}
        self.total_peak = 0.
        self.total_impulse = 0.
        self.early_peak = 0.
        self.early_impulse = 0.

    def acceleration(self, timestamp, releasing, acceleration):
        self.last_s = timestamp
        self.last_acceleration = acceleration
        if self.onset is None:
            self.pre_window.append((timestamp, acceleration))

    def touch(self, model, data, t, touch, velocity):
        if t >= touch + IMPACT_S - EPS:
            return
        if abs(t - self.last_s) > EPS or t < touch - EPS or abs(float(data.time) - t - self.dt) > EPS:
            raise ValueError('The contact and acceleration callbacks do not refer to the same native step')
        first = self.onset is None
        if first:
            if abs(t - touch) > EPS:
                raise ValueError('The first hand contact step was not captured')
            self.onset = float(touch)
            self.touch_acceleration = self.last_acceleration.tolist()
            previous = [acceleration for stamp, acceleration in self.pre_window if stamp < t - EPS]
            self.pre_peaks = np.max(previous, axis=0).tolist() if previous else None
            self.early_peaks = self.last_acceleration.copy()
        early = t < touch + EARLY_S - EPS
        if early:
            np.maximum(self.early_peaks, self.last_acceleration, out=self.early_peaks)
            self.early_steps_over_j6 += int(self.last_acceleration[5] > ACCEL_LIMIT)

        loads = Counter()
        for index, contact in enumerate(data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            geom = b if a == self.ball else a if b == self.ball else -1
            if geom not in self.hand:
                continue
            body = self.hand[geom]
            if first and contact.dist <= 0.:
                self.touch_geoms.add(body)
            if contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(model, data, index, self.wrench)
            force = float(max(0., self.wrench[0]))
            if first and force > 0.:
                self.touch_loaded_geoms.add(body)
            loads[body] += force
            group = self.groups.setdefault(body, dict(surface=surface_type(body), contact_rows=0,
                positive_load_rows=0, contact_steps=0, normal_peak_N=0., normal_impulse_Ns=0.,
                first20_peak_N=0., first20_impulse_Ns=0., contact_solref0_s_counts=Counter(),
                loaded_solref0_s_counts=Counter(), contact_solref_pair_counts=Counter(),
                slip_used_impulse_Ns=0., slip_distance_numerator=0.))
            # Read the mixed hand/ball parameters of the solved native contact.
            tau = format(float(contact.solref[0]), '.12g')
            damping_ratio = format(float(contact.solref[1]), '.12g')
            group['contact_rows'] += 1
            group['contact_solref0_s_counts'][tau] += 1
            group['contact_solref_pair_counts'][f'{tau},{damping_ratio}'] += 1
            if force > 0.:
                group['positive_load_rows'] += 1
                group['loaded_solref0_s_counts'][tau] += 1
            if force >= SLIP_LOAD_MIN_N:
                mujoco.mj_jac(model, data, self.ball_jacobian, None, contact.pos, self.ball_body)
                mujoco.mj_jac(model, data, self.hand_jacobian, None, contact.pos, int(model.geom_bodyid[geom]))
                relative = (self.ball_jacobian - self.hand_jacobian) @ velocity
                normal = contact.frame[:3]
                slip = float(np.linalg.norm(relative - (relative @ normal) * normal))
                group['slip_used_impulse_Ns'] += force * self.dt
                group['slip_distance_numerator'] += slip * force * self.dt

        for body, force in loads.items():
            group = self.groups[body]
            group['contact_steps'] += 1
            group['normal_peak_N'] = max(group['normal_peak_N'], force)
            group['normal_impulse_Ns'] += force * self.dt
            if early:
                group['first20_peak_N'] = max(group['first20_peak_N'], force)
                group['first20_impulse_Ns'] += force * self.dt
        total = sum(loads.values())
        self.total_peak = max(self.total_peak, total)
        self.total_impulse += total * self.dt
        if early:
            self.early_peak = max(self.early_peak, total)
            self.early_impulse += total * self.dt

    def result(self, row):
        touch = row['contact_s']
        if (self.onset is None) != (touch is None) or touch is not None and abs(self.onset - touch) > EPS:
            raise ValueError('The saved contact window disagrees with the native hand-touch event')
        if touch is None:
            return None
        weighted_slip = 0.
        slip_impulse = 0.
        for group in self.groups.values():
            numerator = group.pop('slip_distance_numerator')
            impulse = group['slip_used_impulse_Ns']
            group['first100_load_weighted_tangent_speed_m_s'] = numerator / impulse if impulse else None
            weighted_slip += numerator
            slip_impulse += impulse
        return dict(touch_s=self.onset, onset_axis_abs_accel_rad_s2=self.touch_acceleration,
                    preceding20_axis_peak_abs_accel_rad_s2=self.pre_peaks,
                    first20_axis_peak_abs_accel_rad_s2=self.early_peaks.tolist(),
                    onset_j6_over_limit=self.touch_acceleration[5] > ACCEL_LIMIT,
                    preceding20_j6_over_limit=self.pre_peaks is not None and self.pre_peaks[5] > ACCEL_LIMIT,
                    first20_j6_over_limit=bool(self.early_peaks[5] > ACCEL_LIMIT),
                    first20_j6_steps_over_limit=self.early_steps_over_j6,
                    first_touch_bodies=sorted(self.touch_geoms),
                    first_touch_positive_load_bodies=sorted(self.touch_loaded_geoms),
                    first20_normal_peak_N=self.early_peak, first20_impulse_Ns=self.early_impulse,
                    first100_normal_peak_N=self.total_peak, first100_impulse_Ns=self.total_impulse,
                    first100_load_weighted_tangent_speed_m_s=(weighted_slip / slip_impulse if slip_impulse else None),
                    first100_tangent_speed_load_coverage=(slip_impulse / self.total_impulse
                                                          if self.total_impulse else None),
                    first100_by_body=self.groups)


def physical_launches(launches):
    return [[heading, start.tolist(), velocity.tolist(), target.tolist(), incoming.tolist()]
            for heading, start, velocity, target, incoming in launches]


def run_policy(platform, fixture, mode, calibration):
    seed, tape = fixture['seed'], fixture['launcher']
    probes, metadata = [], {}
    guard = None
    if platform == 'fixed':
        calibration_model, setup = calibration
        world, guard = ready.launcher_prefix(calibration_model, setup, tape)
        tape = tape[:len(world)]

    old_compare = sequence.compare
    old_sequence = sequence.run_observed_sequence
    old_case = contact_preview.run_case

    def capture_sequence(model, data, launches, **kwargs):
        hand, profile = material_profile(model, mode)
        metadata.update(profile=profile, world_launches_sha256=manifest_sha256(physical_launches(launches)))

        def compare(*args, trial_options=None, **config):
            probe = ImpactProbe(model, hand)
            probes.append(probe)
            options = dict(trial_options or {})
            if options.get('arm_acceleration_observer') is not None:
                raise ValueError('Expected stock arm policy before attaching numeric-contact telemetry')
            options['arm_acceleration_observer'] = probe.acceleration

            def run_case(*arguments, step_observer, **settings):
                def touch(m, d, t, onset, close, velocity, reference):
                    # The core invokes this before refreshing post-step kinematics
                    # and supplies the generalized velocity it saved before mj_step.
                    probe.touch(m, d, t, onset, velocity)
                    step_observer(m, d, t, onset, close, velocity, reference)

                return old_case(*arguments, step_observer=touch, **settings)

            with patch.object(contact_preview, 'run_case', run_case):
                return old_compare(*args, trial_options=options, **config)

        try:
            with patch.object(sequence, 'compare', compare):
                return old_sequence(model, data, launches, **kwargs)
        finally:
            if model_sha256(model) != profile['configured_model_sha256']:
                raise ValueError('The compiled treatment drifted during the continuous rollout')

    if platform == 'fixed':
        with patch.object(fixed, 'run_observed_sequence', capture_sequence):
            branch = fixed.run_policy(seed, tape, enabled=True, ready_posture=setup['ready_q_rad']['raised_ready'],
                                      release_reset_type=ready.FixedHeadingReleaseReset)
        ready.annotate(branch, 'raised_ready', setup, world)
    else:
        with patch.object(mobile_core, 'run_observed_sequence', capture_sequence):
            branch = mobile.run_policy(seed, tape, 'plan_gated')
    rows = branch['rows']
    if len(rows) != len(probes):
        raise ValueError('The native impact trace and completed shots do not match')
    for row, probe in zip(rows, probes, strict=True):
        row['numeric_contact'] = probe.result(row)
    branch.update(metadata, launcher_floor_guard=guard)
    branch['unlaunched'] = [
        dict(shot=i + 1, scheduled_s=i * PERIODS[platform],
             reason='physical_cadence_stopped' if branch['cadence_failure'] else
             'insufficient_floor_clearance' if guard is not None and guard['shot'] == i + 1 else
             'launcher_stopped_after_unsafe_slot')
        for i in range(len(rows), len(fixture['launcher']))
    ]
    return branch


def layout(platform, seeds, modes):
    order = ()
    result = []
    for index, seed in enumerate(seeds):
        offset = index % len(modes)
        if offset == 0:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1477]))
            order = tuple(rng.permutation(modes).tolist())
        if platform == 'fixed':
            tape = plan(index, seeds=seeds)
            tape['groups'] = [angle_band(spec[0]) for _, spec in tape['launcher']]
        else:
            launches, groups = confirmation_tape(seed)
            tape = dict(seed=seed, launcher=launches, groups=groups)
        tape.update(order=list(order[offset:] + order[:offset]), period_s=PERIODS[platform])
        result.append(tape)
    return json.loads(json.dumps(result))


def descriptive(trials):
    rows = [row for trial in trials for row in trial['rows']]
    contacts = [row['numeric_contact'] for row in rows if row['numeric_contact'] is not None]
    plans = sum(row['plan_s'] is not None for row in rows)
    surfaces = {key: dict(first_touches=0, positive_load_first_touches=0, first100_contacts=0,
                         solver_solref0_s=Counter(), loaded_solref0_s=Counter(), solver_solref_pair=Counter())
                for key in ('palm', 'tip', 'finger')}
    for contact in contacts:
        for kind, summary in surfaces.items():
            summary['first_touches'] += any(surface_type(body) == kind for body in contact['first_touch_bodies'])
            summary['positive_load_first_touches'] += any(surface_type(body) == kind
                                                          for body in contact['first_touch_positive_load_bodies'])
            bodies = [body for body in contact['first100_by_body'].values() if body['surface'] == kind]
            summary['first100_contacts'] += bool(bodies)
            for body in bodies:
                summary['solver_solref0_s'].update(body['contact_solref0_s_counts'])
                summary['loaded_solref0_s'].update(body['loaded_solref0_s_counts'])
                summary['solver_solref_pair'].update(body['contact_solref_pair_counts'])

    def median(key):
        values = [contact[key] for contact in contacts if contact[key] is not None]
        return float(np.median(values)) if values else None

    return dict(launched=len(rows), forecast=sum(row['forecast_s'] is not None for row in rows),
                applied_plan=plans, launched_without_plan=len(rows) - plans,
                unlaunched=sum(len(trial['unlaunched']) for trial in trials), touched=len(contacts),
                held=sum(row['held'] for row in rows), qualified=sum(row['qualified'] for row in rows),
                touch_j6_over_limit=sum(r['onset_j6_over_limit'] for r in contacts),
                pre20_j6_over_limit=sum(r['preceding20_j6_over_limit'] for r in contacts),
                first20_j6_over_limit=sum(r['first20_j6_over_limit'] for r in contacts),
                median_first20_normal_peak_N=median('first20_normal_peak_N'),
                median_first20_impulse_Ns=median('first20_impulse_Ns'),
                median_first100_normal_peak_N=median('first100_normal_peak_N'),
                median_first100_impulse_Ns=median('first100_impulse_Ns'),
                median_first100_load_weighted_tangent_speed_m_s=median('first100_load_weighted_tangent_speed_m_s'),
                median_first100_tangent_speed_load_coverage=median('first100_tangent_speed_load_coverage'),
                by_contact_surface=surfaces)


def paired_summary(platform, episodes, modes, complete, *, select=True):
    effects = {}
    for mode in modes[1:]:
        blocks = [rows_pair(ep[BASE]['rows'], ep[mode]['rows'], len(ep['launcher'])) for ep in episodes]
        metrics = {}
        for key in ('held', 'qualified'):
            delta = [[int(bool(right and right[key])) - int(bool(left and left[key]))
                      for left, right in block] for block in blocks]
            gains = sum(d > 0 for block in delta for d in block)
            losses = sum(d < 0 for block in delta for d in block)
            metrics[key] = dict(gains=gains, losses=losses, net=gains - losses,
                                tape_bootstrap_95_pp=cluster_interval(delta, lambda d: 100. * sum(d), len))
        effects[mode] = dict(**metrics, coverage_and_qualified_per_minute=summarize(
            episodes, mode, platform, baseline=BASE))
    eligible = [mode for mode in modes[1:] if effects[mode]['qualified']['net'] > 0
                and effects[mode]['held']['net'] >= 0]
    selected = max(eligible, key=lambda m: (effects[m]['qualified']['net'], effects[m]['held']['net'],
                                            -MODES.index(m))) if select and complete and eligible else None
    factorial = {}
    if tuple(modes) == MODES:
        scheduled = sum(len(ep['launcher']) for ep in episodes)
        for key in ('held', 'qualified'):
            scores = np.array([[sum(row[key] for row in ep[mode]['rows']) for mode in MODES] for ep in episodes])
            factorial[key] = {}
            for name, weights in CONTRASTS.items():
                tape_effects = [(float(effect), len(ep['launcher']))
                                for effect, ep in zip(scores @ weights, episodes, strict=True)]
                factorial[key][name] = dict(net_throw_equivalent=float(sum(value for value, _ in tape_effects)),
                    difference_pp=float(sum(value for value, _ in tape_effects) * 100. / scheduled),
                    tape_bootstrap_95_pp=cluster_interval(tape_effects, lambda row: row[0] * 100., lambda row: row[1]))
    return dict(policies={mode: descriptive([ep[mode] for ep in episodes]) for mode in modes},
                paired=effects, factorial=factorial, selected_confirmation_policy=selected)


def default_output(platform, cohort):
    return RUNS / f'single_arm_pad_numeric_{platform}_{cohort}.json'


def replication_preflight(platform, fixtures, calibration):
    # Compile the same model and use the same launcher guards as the timed runs.
    if platform == 'fixed':
        model, setup = calibration
        legal = [ready.launcher_prefix(model, setup, fixture['launcher'])
                 for fixture in fixtures]
        launch_counts = [len(world) for world, _ in legal]
        guards = [guard for _, guard in legal]
    else:
        model, _, options, _ = mobile.prepare_sequence()
        from experiments.mixed_mobile_observed_catch import short_launch
        from experiments.wide_observed_catch import launch_conditions

        legal = [[short_launch(model, spec) if kind == 'short' else
                  launch_conditions(model, options['intercept_origin'], spec)
                  for kind, spec in fixture['launcher']] for fixture in fixtures]
        launch_counts = [len(world) for world in legal]
        guards = [None] * len(fixtures)
    original = model.geom_solref.copy()
    profiles = {}
    for mode in POSTER_MODES:
        try:
            _, profiles[mode] = material_profile(model, mode)
        finally:
            model.geom_solref[:] = original
    baseline, softened = (profiles[mode] for mode in POSTER_MODES)
    if baseline['native_model_sha256'] != softened['native_model_sha256']:
        raise ValueError('The preflight compiled different models for the two materials')
    target = np.asarray(softened['projectile_geom_solref'])
    for before, after in zip(baseline['surfaces'], softened['surfaces'], strict=True):
        pair0 = (target + np.asarray(before['geom_solref'])) / 2
        pair1 = (target + np.asarray(after['geom_solref'])) / 2
        stiffness_ratio = float((np.prod(pair0)/np.prod(pair1))**2)
        damping_ratio = float(pair0[0]/pair1[0])
        expected_k = 1. if before['surface'] == 'palm' else .75
        if not np.allclose((stiffness_ratio, damping_ratio), (expected_k, 1.), rtol=0., atol=1.e-12):
            raise ValueError('A material preflight changed the wrong stiffness or damping')
    orders = Counter(tuple(fixture['order']) for fixture in fixtures)
    if orders != {POSTER_MODES: len(fixtures)//2, POSTER_MODES[::-1]: len(fixtures)//2}:
        raise ValueError('The replication order is not counterbalanced')
    return dict(profiles=profiles, legal_prefix_counts=launch_counts, launcher_floor_guards=guards,
                scheduled_per_mode=sum(len(fixture['launcher']) for fixture in fixtures))


def validate(platform, cohort, output, limit, *, development_path=None):
    seeds = COHORTS[platform][cohort]
    modes = MODES
    development_sha = None
    if cohort == 'confirmation':
        source = development_path or default_output(platform, 'development')
        previous = ready.read_checkpoint(source)
        settings = previous['settings']
        if (not previous['complete'] or settings['platform'] != platform or settings['cohort'] != 'development'
                or settings['seeds'] != list(COHORTS[platform]['development']) or settings['modes'] != list(MODES)):
            raise ValueError('Confirmation requires the complete frozen development comparison for this platform')
        candidate = paired_summary(platform, previous['episodes'], MODES, complete=True)['selected_confirmation_policy']
        if candidate is None:
            raise ValueError('No development arm improved qualified catches while preserving holds')
        modes = (BASE, candidate)
        development_sha = manifest_sha256(previous)
    elif cohort == 'poster_replication':
        if development_path is not None:
            raise ValueError('The preselected poster replication must not read a development report')
        modes = POSTER_MODES

    calibration = ready.calibration() if platform == 'fixed' else None
    fixtures = layout(platform, seeds, modes)
    settings = dict(schema='single_arm_pad_numeric_finger_factorial_v1', platform=platform, cohort=cohort, modes=list(modes),
                    seeds=list(seeds), layout_sha256=manifest_sha256(fixtures), period_s=PERIODS[platform],
                    fixed_ready_calibration=calibration[1] if calibration else None, development_sha256=development_sha,
                    treatment='Only the compiled solref of the 16 finger collision surfaces; local numeric analogue.',
                    treatment_reference='Chosen effective projectile–finger k and b multipliers at shared impedance and penetration.',
                    stiffness_damping_factors={mode: list(FACTORS[mode]) for mode in modes},
                    tangent_velocity_min_load_N=SLIP_LOAD_MIN_N,
                    qualification='Stock seven-axis qualified catch; every scheduled slot is in the denominator.')
    preflight = None
    if cohort == 'poster_replication':
        preflight = replication_preflight(platform, fixtures, calibration)
        settings.update(selection='Independent fixed treatment. No outcome-dependent material selection.',
                        scheduled_per_mode=preflight['scheduled_per_mode'],
                        preflight_profiles_sha256=manifest_sha256(preflight['profiles']))
    report = ready.read_checkpoint(output) if output.exists() or output.with_suffix('.tmp').exists() else {
        'settings': settings, 'episodes': [], 'complete': False, 'profiles': {}}
    episodes = report['episodes']
    if report['settings'] != settings or len(episodes) > len(fixtures):
        raise ValueError('Checkpoint does not match the frozen material comparison')
    for episode, fixture in zip(episodes, fixtures, strict=False):
        if any(episode[key] != value for key, value in fixture.items()):
            raise ValueError('A stored launcher or random order differs from the frozen fixture')
    start = len(episodes) - bool(episodes and any(mode not in episodes[-1] for mode in modes))
    stop = len(fixtures) if limit is None else min(len(fixtures), start + limit)
    for index in range(start, stop):
        fixture = fixtures[index]
        if index == len(episodes):
            episodes.append(fixture.copy())
        episode = episodes[index]
        for mode in fixture['order']:
            if mode in episode:
                continue
            trial = run_policy(platform, fixture, mode, calibration)
            profile = trial['profile']
            if preflight is not None and profile != preflight['profiles'][mode]:
                raise ValueError('Native rollout material differs from the frozen preflight')
            existing = report['profiles'].setdefault(mode, profile)
            if profile != existing:
                raise ValueError('A model profile changed across paired tapes')
            for other in modes:
                if other in episode and any(episode[other][key] != trial[key] for key in (
                        'world_launches_sha256', 'initial_state_sha256', 'launcher_floor_guard')):
                    raise ValueError('The matched materials did not start from the same state and launch commands')
            if any(p['native_model_sha256'] != profile['native_model_sha256'] for p in report['profiles'].values()):
                raise ValueError('Materials were compiled on different physical models')
            episode[mode] = trial
            complete = index + 1 == len(fixtures) and all(arm in episode for arm in modes)
            completed = [ep for ep in episodes if all(arm in ep for arm in modes)]
            if completed:
                report['summary'] = paired_summary(platform, completed, modes, complete,
                                                   select=cohort != 'poster_replication')
            report['complete'] = complete
            ready.write_checkpoint(output, report)
            raw = trial['rows']
            print(platform, cohort, fixture['seed'], mode, f'{len(raw)}/{len(fixture["launcher"])}',
                  sum(r['held'] for r in raw), sum(r['qualified'] for r in raw),
                  trial['cadence_failure'], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('platform', choices=tuple(COHORTS))
    parser.add_argument('--cohort', choices=('development', 'confirmation', 'poster_replication'), required=True)
    parser.add_argument('--tapes-this-run', type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--development-report', type=Path)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.tapes_this_run is not None and args.tapes_this_run < 1:
        parser.error('--tapes-this-run must be positive')
    if args.plan_only:
        seeds = COHORTS[args.platform][args.cohort]
        if args.cohort == 'poster_replication':
            if args.development_report is not None:
                parser.error('poster_replication does not take a development report')
            fixtures = layout(args.platform, seeds, POSTER_MODES)
            calibration = ready.calibration() if args.platform == 'fixed' else None
            preflight = replication_preflight(args.platform, fixtures, calibration)
            print(json.dumps(dict(platform=args.platform, cohort=args.cohort, modes=POSTER_MODES,
                                  period_s=PERIODS[args.platform], layout_sha256=manifest_sha256(fixtures),
                                  preflight_profiles_sha256=manifest_sha256(preflight['profiles']),
                                  fixtures=fixtures, preflight=preflight, physics_steps=0),
                             allow_nan=False))
            return
        for fixture in layout(args.platform, seeds, MODES):
            print(fixture['seed'], len(fixture['launcher']), fixture['groups'], fixture['order'])
        return
    validate(args.platform, args.cohort, args.output or default_output(args.platform, args.cohort),
             args.tapes_this_run, development_path=args.development_report)


if __name__ == '__main__':
    main()
