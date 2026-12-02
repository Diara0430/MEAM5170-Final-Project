"""Independent, paired holdout of the pinned team contact-prediction pipeline."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from experiments import tactile_ablation

COMMIT = "41e2bb1894df4364366cec627246ff02d7a0167f"


COHORTS = {'holdout': tuple(range(24101, 24105)), 'confirmation': tuple(range(24105, 24113))}
WINDS = ('calm', 'steady', 'gust')
SHAPES = ('box', 'cylinder', 'ellipsoid', 'rock')
MODES = {'blind_d20': 'truth', 'pred_blind_d20': 'predictive'}
EPS = 1.e-8


class PhysicalAudit:
    def __init__(self, model, fixture):
        self.fixture = fixture
        joints = [model.joint(f'joint{i}') for i in range(1, 8)]
        self.dofs = [int(j.dofadr[0]) for j in joints]
        self.qpos = [int(j.qposadr[0]) for j in joints]
        self.actuators = [model.actuator(f'act{i}').id for i in range(1, 8)]
        self.force_caps = np.max(np.abs(model.actuator_forcerange[self.actuators]), axis=1)
        joint_ranges = np.array([j.range for j in joints])
        ctrl_ranges = model.actuator_ctrlrange[self.actuators]
        self.lower = np.maximum(joint_ranges[:, 0], ctrl_ranges[:, 0])
        self.upper = np.minimum(joint_ranges[:, 1], ctrl_ranges[:, 1])
        self.dt = float(model.opt.timestep)
        self.start = None
        self.last_v = None
        self.touch = None
        self.forecast = None
        self.detected = None
        self.finger_steps = 0
        self.hold_steps = 0
        self.steps = 0
        self.floor = False
        self.peak_accel = self.peak_speed = self.peak_effort = self.drift = 0.
        self.margin = float('inf')

    def observe(self, model, data, info, observer, tracker, *_):
        t = float(data.time)
        v = data.qvel[self.dofs]
        if self.start is None:
            flight = data.joint('flight')
            if (t != 0. or flight.qpos[:3].tolist() != self.fixture['position_m']
                    or flight.qvel[:3].tolist() != self.fixture['velocity_m_s']):
                raise ValueError('Native launched state disagrees with the frozen fixture')
            self.start = dict(time_s=t, flight_qpos=flight.qpos.tolist(), flight_qvel=flight.qvel.tolist(),
                              arm_qpos=data.qpos[self.qpos].tolist(), arm_qvel=v.tolist(), ctrl=data.ctrl.tolist(),
                              applied_world_force=data.xfrc_applied[model.body('projectile').id].tolist())
        else:
            self.steps += 1
            if abs(t - self.steps * self.dt) > EPS:
                raise ValueError('One or more scoring-frame intervals were missing')
            self.peak_speed = max(self.peak_speed, float(np.max(np.abs(v))))
            self.peak_accel = max(self.peak_accel, float(np.max(np.abs(v - self.last_v)) / self.dt))
            self.peak_effort = max(self.peak_effort, float(np.max(np.abs(data.actuator_force[self.actuators]) / self.force_caps)))
            q = data.qpos[self.qpos]
            self.margin = min(self.margin, float(np.min(q - self.lower)), float(np.min(self.upper - q)))
        self.last_v = v.copy()
        if self.forecast is None and observer.estimate is not None:
            estimate = observer.estimate
            latest = float(observer.frames[-1][0])
            if latest + observer.latency_s > estimate.time + EPS or estimate.time > t + EPS:
                raise ValueError('The observer became available before the latest frame arrived')
            self.forecast = dict(first_estimate_s=float(estimate.time), latest_frame_capture_s=latest,
                                 delivered_frames=len(observer.frames))
        self.touch = info['first_contact_s']
        if self.detected is None and getattr(tracker, 'touched', False) and self.touch is not None:
            self.detected = t
            if t < self.touch + .020 - EPS:
                raise ValueError('Arm filter claimed the delayed real contact before it was delivered')
        self.floor |= info['floor']
        if self.touch is not None and t >= self.touch + .3 - 1.e-10:
            self.hold_steps += 1
            self.finger_steps += int(info['finger_contact'])
            self.drift = max(self.drift, float(info['drift_mm']))

    def finish(self, row):
        physical_hold = (self.touch is not None and not self.floor and self.hold_steps > 0
                         and self.finger_steps == self.hold_steps and self.drift <= 25.)
        held = bool(row['accepted'] and physical_hold)
        if held and self.steps * self.dt < self.touch + 2.3 - self.dt - EPS:
            raise ValueError('A physically held trial did not reach the native two-second hold endpoint')
        qualified = (held and self.peak_speed <= 1. and self.peak_accel <= 4.
                     and self.margin >= 0. and self.peak_effort <= 1.000001)
        if (physical_hold != bool(row['physical_hold']) or held != bool(row['held'])
                or qualified != bool(row['qualified']) or self.touch != row['first_contact_s']):
            raise ValueError('Independent continuous hold or seven-axis score disagrees with native result')
        metrics = dict(peak_accel=self.peak_accel, peak_speed=self.peak_speed, force_fraction=self.peak_effort,
                       joint_margin_rad=self.margin, drift_mm=self.drift)
        if any(abs(v - row[k]) > EPS for k, v in metrics.items()):
            raise ValueError(f'Measured score components disagree with official row: {metrics}')
        return dict(initial=self.start, first_forecast=self.forecast, first_latched_actual_contact_s=self.detected,
                    floor_contact=self.floor, scoring_hold_steps=self.hold_steps, finger_contact_steps=self.finger_steps,
                    native_steps=self.steps, recomputed_scores=dict(physical_hold=physical_hold, held=held,
                                                                    qualified=qualified, **metrics))


def freeze(native, models, seeds):
    fixtures = []
    for index, seed in enumerate(seeds):
        shape = SHAPES[index % len(SHAPES)]
        for task, profiles in (('ball', WINDS), (shape, ('none',))):
            model = models[task]
            start_palm = native.capture_center(native.initial(model))
            for case, p, v, duration, *_ in native.throws(start_palm, model.opt.gravity, seed):
                if case not in (0, 1):
                    continue
                for condition in profiles:
                    order = tuple(MODES) if len(fixtures) % 2 == 0 else tuple(reversed(MODES))
                    fixtures.append(dict(seed=seed, case=case, task=task, condition=condition, order=list(order),
                                         position_m=p.tolist(), velocity_m_s=v.tolist(), duration_s=duration))
    if len(fixtures) != 8 * len(seeds):
        raise ValueError('Frozen design must contain eight pairs per seed')
    return fixtures


def run_branch(native, model, fixture, mode):
    from experiments import contact_preview

    audit = PhysicalAudit(model, fixture)
    is_ball = fixture['task'] == 'ball'
    factory = native.blind(native.SphereCageClosure if is_ball else native.LeadClosure)
    p, v = (np.asarray(fixture[key]) for key in ('position_m', 'velocity_m_s'))
    kwargs = dict(hand_factory=factory, contact_detection_delay=.020, post_contact_object=MODES[mode],
                  record_frame=audit.observe)
    official_run_case = contact_preview.run_case
    verified = {}
    created = []

    def observed_case(*args, **options):
        if (verified or options['contact_detection_delay'] != .020
                or options['post_contact_object'] != MODES[mode] or native.timing.mode() != 'fixed'
                or options['observer'].latency_s != .020 or options['observer'].noise_m != .002):
            raise ValueError('Physical runner did not use the official visual, blind and delayed conditions')
        make_hand = options['hand_controller_factory']

        def observed_hand(*hand_args):
            controller = make_hand(*hand_args)
            if type(controller) is not factory:
                raise ValueError('Official blind hand was replaced')
            created.append(controller)
            return controller

        verified.update(arm_after_contact=options['post_contact_object'], contact_signal_delay_s=.020,
                        per_contact_hand_feedback=False, camera_delay_s=float(options['observer'].latency_s),
                        camera_noise_m=float(options['observer'].noise_m), hand_factory=factory.__name__, timing=native.timing.mode())
        options['hand_controller_factory'] = observed_hand
        return official_run_case(*args, **options)

    with patch.object(contact_preview, 'run_case', observed_case):
        if is_ball:
            row = native.ball_run(model, fixture['seed'], fixture['case'], p, v, fixture['duration_s'],
                                  fixture['condition'], 'original', 'normal', 'wind', .08, **kwargs)
        else:
            row = native.shape_catch.simulate(model, fixture['seed'], fixture['case'], p, v, 'normal', 'support',
                                             spins=(2., 5., 10.), shape=fixture['task'], grasp='early_close', **kwargs)
    if not verified or len(created) != 1:
        raise RuntimeError('The official scoring callback was not reached')
    verified['blind_observe_calls'] = int(getattr(created[0], 'blind_calls', 0))
    return dict(row=row, mode_sensed=verified, physical=audit.finish(row))


def summarize(pairs):
    seeds = sorted({p['fixture']['seed'] for p in pairs})

    def group(subset):
        sectors = {}
        for metric in ('held', 'qualified'):
            by_policy = [[int(p['results'][mode]['row'][metric]) for p in subset] for mode in MODES]
            paired = np.subtract(by_policy[1], by_policy[0])
            seed_deltas = {seed: (int(sum(delta for p, delta in zip(subset, paired, strict=True) if p['fixture']['seed'] == seed)),
                                  sum(p['fixture']['seed'] == seed for p in subset)) for seed in seeds}
            usable = np.asarray([row for row in seed_deltas.values() if row[1]])
            ci = None
            if len(usable) >= 2:
                picks = np.random.default_rng(24100).integers(len(usable), size=(10000, len(usable)))
                timing = usable[picks].sum(axis=1)
                ci = np.quantile(100. * timing[:, 0] / timing[:, 1], [.025, .975]).tolist()
            sectors[metric] = dict(by_mode=dict(zip(MODES, map(sum, by_policy), strict=True)),
                                   gained=int(np.count_nonzero(paired > 0)), lost=int(np.count_nonzero(paired < 0)),
                                   seed_cluster_percentile_95_pp=ci, seeds_with_trials=int(len(usable)))
        return dict(pairs=len(subset), **sectors)

    return dict(all=group(pairs), by_wind={wind: group([p for p in pairs if p['fixture']['condition'] == wind]) for wind in WINDS},
                mixed_rotating_objects=group([p for p in pairs if p['fixture']['task'] in SHAPES]))


def save(output, report):
    def native_value(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f'Unsupported raw result value: {type(value).__name__}')

    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(report, allow_nan=False, indent=2, default=native_value) + '\n', encoding='utf-8')
    temp.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=COHORTS, default='holdout')
    parser.add_argument('--output', required=True, type=Path, help='JSON checkpoint and scores for this cohort')
    args = parser.parse_args()
    seeds = COHORTS[args.cohort]
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    native = tactile_ablation
    models = {shape: native.build_scene(shape) for shape in ('ball', *SHAPES)}
    fixtures = freeze(native, models, seeds)
    settings = dict(commit=COMMIT, seeds=list(seeds), cases=[0, 1], scheduled_pairs=len(fixtures), fixed_timing=True,
                    variant_semantics=MODES, camera='Official normal simulated 50Hz camera, 2 mm and 20 ms.',
                    scope='New seed holdout of the official tactile_ablation conditions. 24 balls across three wind profiles and 8 rotating objects (2 per shape); the original final cohort used 96 per wind and 96 per shape. A variant changes arm braking and post-contact model information, while preserving the same delayed touch flag and blind hand. No hardware claim.',
                    inference='Four paired sequence seeds are exploratory. Mixed-shape uncertainty is across four seeds with shape confounded with seed; no per-shape rates.')
    if args.cohort == 'confirmation':
        settings.update(cohort='confirmation', scope=(
            'Independent confirmation of the official tactile_ablation conditions. 48 balls across three wind profiles '
            'and 16 rotating objects (4 per shape); the original final cohort used 96 per wind and 96 per shape. '
            'The tested variant changes arm braking and post-contact model information while preserving the delayed '
            'touch flag and blind hand. Fixed-timing MuJoCo simulation.'),
            inference='Eight new seeds with fixed task and shape counts before simulation. Aggregate mixed-shape comparisons only.')
    report = json.loads(output.read_text(encoding='utf-8')) if output.exists() else dict(
        settings=settings, fixture_plan=fixtures, pairs=[], complete=False)
    if report['settings'] != settings or report['fixture_plan'] != fixtures:
        raise ValueError('The frozen archive has changed')
    if report['complete']:
        print(f'{output.name}: already complete with {len(report["pairs"])} matched pairs', flush=True)
        return
    save(output, report)
    native.timing.set_mode('fixed')
    for fixture in fixtures[len(report['pairs']):]:
        started = perf_counter()
        results = {mode: run_branch(native, models[fixture['task']], fixture, mode) for mode in fixture['order']}
        a, b = [branch['physical']['initial'] for branch in results.values()]
        if a != b:
            raise ValueError('Actual native launches differ between the paired methods')
        if any(branch['physical']['first_forecast'] != next(iter(results.values()))['physical']['first_forecast']
               for branch in results.values()):
            raise ValueError('The first delivered visual fit differs between paired methods')
        report['pairs'].append(dict(fixture=fixture, results=results, both_native_launch_states_match=True,
                                    wall_s=perf_counter() - started))
        report['complete'] = len(report['pairs']) == len(fixtures)
        if report['complete']:
            report['summary'] = summarize(report['pairs'])
        save(output, report)
        print(len(report['pairs']), fixture['seed'], fixture['task'], fixture['case'], fixture['condition'],
              {mode: (b['row']['held'], b['row']['qualified']) for mode, b in results.items()},
              f'{perf_counter() - started:.2f}s', flush=True)
    print(f'{output.name}: {len(report["pairs"])} matched pairs, complete={report["complete"]}', flush=True)


if __name__ == '__main__':
    main()
