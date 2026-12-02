"""Pair two finger materials with two sphere-center inputs on continuous mobile tapes."""

import argparse
from collections import Counter
from itertools import zip_longest
from pathlib import Path
import json
from unittest.mock import patch

import mujoco
import numpy as np

from experiments import contact_preview, fixed_heading_ready as checkpoint
from experiments import mobile_plan_gated_confirmation as mobile
from experiments import single_arm_pad_numeric_live as material
from experiments import sphere_tactile_center_pair as geometry
from experiments.hand_material_parameters import collision_bodies
from experiments.mobile_preshape_transfer import confirmation_tape
from experiments.single_arm_evidence_audit import cluster_interval
from experiments.speed_range_catch import FLAT, RISE, SPEED_GROUPS, varied_front
from experiments.tactile_sphere_center import (
    CENTER_INLIER_M, MAX_ESTIMATE_AGE_S, MIN_LOAD_N, WEIGHT_CAP_N, TactileSphereMixin,
)


RUNS = Path(__file__).resolve().parents[1] / 'runs'
COHORTS = {'development': tuple(range(18701, 18709)), 'confirmation': tuple(range(18721, 18729))}
CELLS = {
    'full20_stock': ('full20', 'stock_geometry'),
    'k75_stock': ('finger_k75', 'stock_geometry'),
    'full20_tactile': ('full20', 'tactile_center'),
    'k75_tactile': ('finger_k75', 'tactile_center'),
}
PRIMARY = ('full20_tactile', 'k75_tactile')
SIMPLE = {
    'material_with_tactile_center': PRIMARY,
    'material_with_stock_geometry': ('full20_stock', 'k75_stock'),
    'center_with_full20': ('full20_stock', 'full20_tactile'),
    'center_with_k75': ('k75_stock', 'k75_tactile'),
}
WEIGHTS = {'material_main': (-.5, .5, -.5, .5), 'center_main': (-.5, -.5, .5, .5),
           'material_by_center': (1., -1., -1., 1.)}
PERIOD_S = mobile.PERIOD_S
EPS = 1.e-8


def launch_tape(seed):
    """Preserve the established seven-shot route and schedule one fresh fast front."""
    tape, groups = confirmation_tape(seed)
    family = 'horizontal' if seed % 2 else 'rising'
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2391]))
    choice = int(rng.choice([i for i, name in enumerate(groups) if name == family]))
    rising = family == 'rising'
    tape[choice] = varied_front(RISE if rising else FLAT, rng.uniform(*SPEED_GROUPS[-1]), rising, rng)
    return tape, groups


def nominal_labels(tape, groups):
    labels = []
    for (kind, shot), family in zip(tape, groups, strict=True):
        angle = ((shot[0] + 180.) % 360.) - 180.
        bearing = 'front' if abs(angle) < 30. else 'rear' if abs(angle) >= 150. else 'side'
        speed = shot[2] if kind == 'short' else shot[1] / shot[3]
        band = ('under_1.4' if speed < 1.4 else '1.4_to_1.8' if speed < 1.8 else
                '1.8_to_2.2' if speed < 2.2 else '2.2_to_2.6')
        labels.append(dict(family=family, bearing=bearing, heading_deg=float(angle), speed_band_m_s=band,
                           nominal_horizontal_speed_m_s=float(speed)))
    return labels


def fixtures_for(cohort):
    fixtures = material.layout('mobile', COHORTS[cohort], tuple(CELLS))
    for fixture in fixtures:
        tape, groups = launch_tape(fixture['seed'])
        fixture.update(launcher=tape, groups=groups, labels=nominal_labels(tape, groups))
    return json.loads(json.dumps(fixtures, allow_nan=False))


class LoadedMaterialAudit:
    """Observe first loaded contacts involving the finger material mask."""

    def __init__(self, model):
        self.model = model
        self.ball = model.geom('projectile').id
        self.fingers = {geom for geom, body in collision_bodies(model).items()
                        if material.surface_type(body) != 'palm'}
        self.wrench = np.empty(6)
        self.started = False
        self.impact, self.other = None, None

    def observe(self, data, onset):
        # The runner also emits one pre-step frame at t=launch. Its constraint
        # forces did not act during the recorded launch interval.
        if not self.started:
            self.started = True
            return
        if self.impact is not None and self.other is not None:
            return
        for index, contact in enumerate(data.contact):
            pair = (int(contact.geom1), int(contact.geom2))
            if contact.efc_address < 0 or not any(geom in self.fingers for geom in pair):
                continue
            projectile_contact = self.ball in pair
            if (self.impact if projectile_contact else self.other) is not None:
                continue
            mujoco.mj_contactForce(self.model, data, index, self.wrench)
            load = float(self.wrench[0])
            if not np.isfinite(load) or load < MIN_LOAD_N:
                continue
            event = dict(step_end_s=float(data.time), touch_already_reported=onset is not None,
                         normal_load_N=load, effective_solref=contact.solref.tolist(),
                         bodies=[self.model.body(int(self.model.geom_bodyid[geom])).name for geom in pair])
            if projectile_contact:
                self.impact = event
            else:
                self.other = event


def check_contact_material(row, material_mode, activity):
    baseline = np.array([.02, 1.])
    treated = np.array([.02, 1. / np.sqrt(.75)]) if material_mode == 'finger_k75' else baseline
    impact = row['numeric_contact']
    if impact is not None:
        for info in impact['first100_by_body'].values():
            expected = baseline if info['surface'] == 'palm' else treated
            for pair in info['contact_solref_pair_counts']:
                if not np.allclose([float(value) for value in pair.split(',')], expected, rtol=0., atol=1.e-10):
                    raise ValueError('A native hand–sphere contact used a different pair material')
    if activity.impact is not None and not np.allclose(activity.impact['effective_solref'], treated, rtol=0., atol=1.e-10):
        raise ValueError('The first loaded finger contact has the wrong effective material')
    return dict(first_loaded_finger_projectile=activity.impact, first_loaded_finger_other=activity.other)


def support_type(row):
    if row['contact_s'] is None:
        return 'no_touch'
    loaded = set(row['preshape_trace']['first_loaded_groups'] or ())
    digits = loaded - {-1}
    if not loaded:
        return 'no_contact_above_load_threshold'
    if not digits:
        return 'palm_only'
    if len(digits) == 1:
        return 'one_digit_with_palm' if -1 in loaded else 'one_digit'
    return 'multiple_digits_with_palm' if -1 in loaded else 'multiple_digits'


def run_cell(fixture, cell):
    material_mode, center_mode = CELLS[cell]
    original_policy = mobile.run_policy
    original_case = contact_preview.run_case
    hand_audits, material_audits = [], []

    class ObservedHand(mobile.PlanGatedPreshape):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.first_solved_touch_s = self.first_estimate_s = self.first_paired_s = self.first_thumb_goal_s = None
            self.thumb_goal_commits = 0
            hand_audits.append(self)

        def observe(self, model, data, velocity=None):
            super().observe(model, data, velocity=velocity)
            if self.first_solved_touch_s is None:
                self.first_solved_touch_s = float(data.time)
            estimate = getattr(self.support, 'estimate', None)
            if estimate is not None and self.first_estimate_s is None:
                self.first_estimate_s = estimate.available_s
            if self.support.holding and self.first_paired_s is None:
                self.first_paired_s = float(data.time)

        def command(self, model, data, elapsed):
            previous = self.segment_start
            super().command(model, data, elapsed)
            if self.segment_start is not None and previous != self.segment_start:
                self.thumb_goal_commits += 1
                if self.first_thumb_goal_s is None:
                    self.first_thumb_goal_s = float(data.time)

    def traced_case(model, *args, frame_observer, **kwargs):
        trace = LoadedMaterialAudit(model)
        material_audits.append(trace)

        def record(m, data, info):
            trace.observe(data, info['first_contact_s'])
            frame_observer(m, data, info)

        return original_case(model, *args, frame_observer=record, **kwargs)

    def with_material(seed, tape, policy):
        if seed != fixture['seed'] or tape != fixture['launcher'] or policy != 'plan_gated':
            raise ValueError('The combined experiment changed the stock launcher or mobile hand policy')
        # The material runner enters the ordinary mobile policy again after
        # configuring its compiled model; restore that entry for the nested call.
        with (patch.object(mobile, 'run_policy', original_policy),
              patch.object(contact_preview, 'run_case', traced_case)):
            return material.run_policy('mobile', fixture, material_mode, None)

    with (patch.object(mobile, 'run_policy', with_material),
          patch.object(mobile, 'PlanGatedPreshape', ObservedHand)):
        result = geometry.run_branch('mobile', fixture, center_mode, None, TactileSphereMixin)

    for row, hand, probe in zip(result['rows'], hand_audits, material_audits, strict=True):
        contact_s = row['contact_s']
        first = hand.first_solved_touch_s
        dt = result['profile']['timestep_s']
        if ((contact_s is None) != (first is None) or first is not None and abs(first - contact_s - dt) > EPS
                or any(first is None or time < first - EPS for time in (
                    hand.first_estimate_s, hand.first_paired_s, hand.first_thumb_goal_s) if time is not None)):
            raise ValueError('An estimate, support decision or thumb goal predates completed touch')
        row['factorial_process'] = dict(first_solved_touch_s=first, first_valid_center_s=hand.first_estimate_s,
            first_stable_opposition_s=hand.first_paired_s, accepted_late_thumb_goals=hand.thumb_goal_commits,
            first_accepted_late_thumb_goal_s=hand.first_thumb_goal_s, first_touch_support=support_type(row),
            **check_contact_material(row, material_mode, probe))
    return result


def episode_blocks(episodes):
    blocks = []
    for episode in episodes:
        rows = [episode[mode]['rows'] for mode in CELLS]
        count = len(episode['launcher'])
        if any(len(tape) > count or [row['shot'] for row in tape] != list(range(1, len(tape) + 1)) for tape in rows):
            raise ValueError('Outcomes are no longer aligned with their scheduled throws')
        aligned = list(zip_longest(*rows, [None] * count))
        blocks.append([(label, pair[:-1]) for label, pair in zip(episode['labels'], aligned, strict=True)])
    return blocks


def effects(blocks, *, intervals):
    scheduled = sum(map(len, blocks))
    if not scheduled:
        return None
    comparisons = {}
    factors = {}
    for score in ('held', 'qualified'):
        values = [np.asarray([[int(bool(row and row[score])) for row in pair] for _, pair in block], dtype=int)
                  .reshape(-1, len(CELLS)) for block in blocks]
        comparisons[score] = {}
        factors[score] = {}
        for name, (left, right) in SIMPLE.items():
            a, b = [tuple(CELLS).index(mode) for mode in (left, right)]
            deltas = [rows[:, b] - rows[:, a] for rows in values]
            gains = sum(np.count_nonzero(delta > 0) for delta in deltas)
            losses = sum(np.count_nonzero(delta < 0) for delta in deltas)
            net = int(gains - losses)
            comparisons[score][name] = dict(baseline=left, candidate=right,
                counts=[int(sum(rows[:, k].sum() for rows in values)) for k in (a, b)], gains=int(gains),
                losses=int(losses), difference_pp=100. * net / scheduled,
                qualified_or_held_delta_per_scheduled_minute=60. * net / (PERIOD_S * scheduled),
                difference_bootstrap_95_pp=cluster_interval(deltas, lambda d: 100. * d.sum(), len) if intervals else None)
        for name, weights in WEIGHTS.items():
            contrasts = [rows @ weights for rows in values]
            total = sum(float(delta.sum()) for delta in contrasts)
            factors[score][name] = dict(difference_pp=100. * total / scheduled,
                difference_bootstrap_95_pp=cluster_interval(contrasts, lambda d: 100. * d.sum(), len) if intervals else None)
    return dict(throws=scheduled, paired=comparisons, factorial=factors)


def process_counts(rows):
    groups = Counter()
    direction = {}
    for row in rows:
        process = row['factorial_process']
        name = process['first_touch_support']
        groups[name] += 1
        if row['contact_s'] is not None:
            bucket = direction.setdefault(row['incoming_direction'], dict(touched=0, held=0, qualified=0, speed_m_s=[]))
            bucket['touched'] += 1
            bucket['held'] += row['held']
            bucket['qualified'] += row['qualified']
            bucket['speed_m_s'].append(row['precontact_horizontal_speed_m_s'])
    for bucket in direction.values():
        speeds = bucket.pop('speed_m_s')
        bucket['horizontal_speed_range_m_s'] = [min(speeds), max(speeds)]
    return dict(first_touch_support=dict(groups), observed_flight_direction=direction,
        loaded_finger_projectile_shots=sum(row['factorial_process']['first_loaded_finger_projectile'] is not None for row in rows),
        non_target_loaded_finger_shots=sum(row['factorial_process']['first_loaded_finger_other'] is not None for row in rows),
        non_target_loaded_finger_before_target_touch=sum(bool(
            (event := row['factorial_process']['first_loaded_finger_other']) and not event['touch_already_reported']) for row in rows),
        valid_tactile_center_shots=sum(row['factorial_process']['first_valid_center_s'] is not None for row in rows),
        stable_opposition_shots=sum(row['factorial_process']['first_stable_opposition_s'] is not None for row in rows),
        shots_with_late_thumb_goal=sum(row['factorial_process']['accepted_late_thumb_goals'] > 0 for row in rows),
        late_thumb_goals=sum(row['factorial_process']['accepted_late_thumb_goals'] for row in rows),
        arm_deadline_misses=sum(row['arm_deadline_misses'] or 0 for row in rows),
        qp_overruns=sum(row['qp_overruns'] for row in rows))


def summarize(episodes):
    blocks = episode_blocks(episodes)
    common = [[(label, pair) for label, pair in block if all(row is not None for row in pair)] for block in blocks]
    a, b = [tuple(CELLS).index(mode) for mode in PRIMARY]
    primary_common = [[(label, pair) for label, pair in block if pair[a] is not None and pair[b] is not None] for block in blocks]
    primary_launch_effects = effects(primary_common, intervals=True)
    result = dict(all_scheduled=effects(blocks, intervals=True), all_four_actually_launched=effects(common, intervals=True),
                  primary_pair_actually_launched=None if primary_launch_effects is None else dict(
                      throws=primary_launch_effects['throws'], **{score: primary_launch_effects['paired'][score]['material_with_tactile_center']
                          for score in ('held', 'qualified')}),
                  primary='qualified/material_with_tactile_center', policies={}, scheduled_strata={},
                  matched_touch_with_same_material={})
    count = result['all_scheduled']['throws']
    for mode in CELLS:
        branches = [episode[mode] for episode in episodes]
        rows = [row for branch in branches for row in branch['rows']]
        counts = material.descriptive(branches)
        support_outcomes = {}
        for row in rows:
            label = row['factorial_process']['first_touch_support']
            entry = support_outcomes.setdefault(label, dict(launched=0, held=0, qualified=0))
            entry['launched'] += 1
            entry['held'] += row['held']
            entry['qualified'] += row['qualified']
        result['policies'][mode] = dict(**counts, **process_counts(rows),
            outcome_by_first_touch_support=support_outcomes,
            cadence_failures=sum(branch['cadence_failure'] is not None for branch in branches),
            qualified_per_scheduled_minute=60. * counts['qualified'] / (PERIOD_S * count))
    for key in ('family', 'bearing', 'speed_band_m_s'):
        categories = sorted({label[key] for block in blocks for label, _ in block})
        result['scheduled_strata'][key] = {category: effects(
            [[(label, pair) for label, pair in block if label[key] == category] for block in blocks], intervals=False)
            for category in categories}
    for name in ('center_with_full20', 'center_with_k75'):
        a, b = [tuple(CELLS).index(mode) for mode in SIMPLE[name]]
        pairs = [(rows[a], rows[b]) for block in blocks for _, rows in block if rows[a] and rows[b]]
        exact = [pair for pair in pairs if pair[0]['contact_s'] is not None and
                 pair[0]['hand_geometry']['first_touch_fingerprint'] == pair[1]['hand_geometry']['first_touch_fingerprint']]
        timing = [[row['factorial_process']['first_stable_opposition_s'] for row in pair] for pair in exact]
        timing_deltas = [1000. * (b - a) for a, b in timing if a is not None and b is not None]
        result['matched_touch_with_same_material'][name] = dict(exact_count=len(exact),
            stable_opposition_disagrees=sum((a is None) != (b is None) for a, b in timing),
            paired_stable_time_shifts=len(timing_deltas),
            paired_median_stable_time_shift_ms=float(np.median(timing_deltas)) if timing_deltas else None,
            held=[sum(pair[i]['held'] for pair in exact) for i in (0, 1)],
            qualified=[sum(pair[i]['qualified'] for pair in exact) for i in (0, 1)])
    return result


def settings_for(cohort, fixtures):
    return dict(schema='mobile_material_tactile_factorial_v1', cohort=cohort, cells={k:list(v) for k,v in CELLS.items()},
        seeds=list(COHORTS[cohort]), period_s=PERIOD_S, launcher_plan_sha256=material.manifest_sha256(fixtures),
        planned_throws_per_cell=sum(len(f['launcher']) for f in fixtures),
        primary=dict(score='seven_axis_qualified', baseline=PRIMARY[0], candidate=PRIMARY[1],
            denominator='every scheduled shot including unlaunched slots', bootstrap='entire paired launch tapes'),
        analysis='Both independent cohorts run all four cells; no development-based selection or parameter change. '
                 'All-four-launched and first-touch subsets are descriptive because carryover or contact selection can differ.',
        interaction_weights_by_cell=list(WEIGHTS['material_by_center']),
        tactile_constants=dict(load_threshold_N=MIN_LOAD_N, load_weight_cap_N=WEIGHT_CAP_N,
                               center_inlier_radius_m=CENTER_INLIER_M, maximum_center_age_s=MAX_ESTIMATE_AGE_S),
        ball_material_target=dict(unchanged_palm=True, unchanged_projectile=True, k75_finger=[.020, float(1./np.sqrt(.75))]))


def validate(cohort, output, limit):
    fixtures = fixtures_for(cohort)
    settings = settings_for(cohort, fixtures)
    report = checkpoint.read_checkpoint(output) if output.exists() or output.with_suffix('.tmp').exists() else dict(
        settings=settings, episodes=[], profiles={}, complete=False)
    episodes = report['episodes']
    if settings != report['settings'] or len(episodes) > len(fixtures):
        raise ValueError('Incompatible checkpoint settings or frozen cohort')
    for i, (episode, fixture) in enumerate(zip(episodes, fixtures)):
        if any(episode.get(key) != value for key, value in fixture.items()):
            raise ValueError('A resumed episode changed its frozen tape or branch order')
        observed = [cell for cell in episode['order'] if cell in episode]
        if observed != episode['order'][:len(observed)] or i < len(episodes) - 1 and len(observed) != len(CELLS):
            raise ValueError('The checkpoint does not contain a serial prefix of the frozen order')
    finished_this_run = 0
    for i, fixture in enumerate(fixtures):
        if i == len(episodes):
            episodes.append(fixture.copy())
        record = episodes[i]
        if all(mode in record for mode in CELLS):
            continue
        for mode in fixture['order']:
            if mode in record:
                continue
            branch = run_cell(fixture, mode)
            for prior in (record[cell] for cell in CELLS if cell in record):
                if any(prior[key] != branch[key] for key in ('initial_state_sha256', 'world_launches_sha256')):
                    raise ValueError('The paired branches changed the native starting state or world launcher')
            profile = branch['profile']
            existing = report['profiles'].setdefault(CELLS[mode][0], profile)
            if existing != profile or any(value['native_model_sha256'] != profile['native_model_sha256']
                                          for value in report['profiles'].values()):
                raise ValueError('Physical model or material changed across the four cells')
            record[mode] = branch
            completed = [episode for episode in episodes if all(cell in episode for cell in CELLS)]
            report.update(complete=len(completed) == len(fixtures), summary=summarize(completed) if completed else None)
            checkpoint.write_checkpoint(output, report)
            print(cohort, fixture['seed'], mode, len(branch['rows']), sum(row['qualified'] for row in branch['rows']), flush=True)
        finished_this_run += 1
        if finished_this_run == limit:
            break
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=tuple(COHORTS), required=True)
    parser.add_argument('--tapes-this-run', type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.tapes_this_run is not None and args.tapes_this_run < 1:
        parser.error('--tapes-this-run must be positive')
    if args.plan_only:
        fixtures = fixtures_for(args.cohort)
        print(json.dumps(dict(settings=settings_for(args.cohort, fixtures), fixtures=fixtures), allow_nan=False))
        return
    validate(args.cohort, args.output or RUNS / f'mobile_material_tactile_factorial_{args.cohort}.json', args.tapes_this_run)


if __name__ == '__main__':
    main()
