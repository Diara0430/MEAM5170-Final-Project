"""Compare plan-gated preshape on fresh continuous 2.5-second mobile catch tapes."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from experiments.learned_velocity_match import ROOT
from experiments.mixed_mobile_observed_catch import prepare_sequence, short_launch
from experiments.mobile_plan_gated_preshape import (
    EPS, GATE_M_S, MIN_PLAN_LEAD_S, MIN_SPEED_M_S, PERIOD_S, POLICIES, PRESHAPE_RAD, RAMP_S, RELEASE_AFTER_S,
    FirstAppliedPlan, PlanGatedMPC, PlanGatedPreshape, audit_branch, digest,
    native_state, release_options, run_sequence,
)
from experiments.mobile_preshape_transfer import confirmation_tape
from experiments.single_arm_paired_validation import CadenceViolation, audit, summarize
from experiments.speed_range_catch import SPEED_GROUPS
from experiments.wide_observed_catch import launch_conditions


SEEDS = tuple(range(13661, 13673))
STAGES = ('untreated_prefix', 'direct_increment', 'downstream_no_increment')
SUBSETS = ('baseline_cue_eligible', 'exact_first_cue_increment', 'first_increment_exact_cue',
           'moderate_front_expected', 'arc_after_increment')


def run_policy(seed, tape, policy):
    model, data, root_options, stock_planner = prepare_sequence()
    initial_state = digest(native_state(model, data))
    base = root_options['base_controller']
    hands = []

    def hand_factory(model, hand):
        controller = PlanGatedPreshape(model, hand, base=base, cue=FirstAppliedPlan(),
                                     enabled=policy == 'plan_gated')
        hands.append(controller)
        return controller

    def planner_factory(*args, **kwargs):
        return PlanGatedMPC(*args, **stock_planner.keywords, **kwargs, cue=hands[-1].cue)

    options = release_options(model, root_options, base)
    options['hand_controller_factory'] = hand_factory
    launches = [short_launch(model, spec) if kind == 'short'
                else launch_conditions(model, root_options['intercept_origin'], spec) for kind, spec in tape]
    failure = None
    try:
        rows = run_sequence(model, data, launches, options, planner_factory, seed)
    except CadenceViolation as error:
        rows, failure = error.completed, str(error)
    audit('mobile', rows, period=PERIOD_S)
    if len(rows) > len(hands) or len(rows) != len(tape) and failure is None:
        raise ValueError('The policy silently lost planned launches or hand telemetry')
    for index, row in enumerate(rows):
        row['preshape_trace'] = hands[index].summary()
        audit_branch(row, policy, expected_launch_s=index * PERIOD_S)
        release = row['launch_s'] + RELEASE_AFTER_S
        if row['contact_s'] is not None:
            release = min(release, row['contact_s'] + options['release_dwell'])
        if row['shot'] != index + 1 or abs(row['release_s'] - release) > EPS:
            raise ValueError('The catch changed the shared launch or opening cadence')
    return dict(rows=rows, cadence_failure=failure, initial_state_sha256=initial_state)


def trace(row, key):
    return row['preshape_trace'][key] if row is not None else None


def attribution(episode):
    original, candidate = [episode[policy]['rows'] for policy in POLICIES]
    first_increment = next((i for i, row in enumerate(candidate)
                            if trace(row, 'first_positive_increment_s') is not None), None)
    results = []
    for index, ((kind, spec), group) in enumerate(zip(episode['launcher'], episode['groups'], strict=True)):
        a = original[index] if index < len(original) else None
        b = candidate[index] if index < len(candidate) else None
        cue_a, cue_b = [trace(row, 'first_plan') for row in (a, b)]
        increment = trace(b, 'first_positive_increment_s') is not None
        exact = cue_a is not None and cue_a == cue_b
        later = first_increment is not None and index > first_increment
        stage = 'direct_increment' if increment else 'downstream_no_increment' if later else 'untreated_prefix'
        tags = [stage]
        if cue_a is not None and cue_a['eligibility'] == 'eligible':
            tags.append('baseline_cue_eligible')
        if exact and increment:
            tags.append('exact_first_cue_increment')
            if index == first_increment:
                tags.append('first_increment_exact_cue')
        if group in ('horizontal', 'rising'):
            tags.append('moderate_front_expected')
        if kind == 'arc' and later:
            tags.append('arc_after_increment')
        metrics = []
        for row, cue in ((a, cue_a), (b, cue_b)):
            metrics.append(dict(launched=int(row is not None),
                planned=int(cue is not None), cue_eligible=int(cue is not None and cue['eligibility'] == 'eligible'),
                touched=int(row is not None and row['contact_s'] is not None),
                opposed=int(trace(row, 'first_opposition_after_touch_s') is not None),
                held=int(bool(row and row['held'])), qualified=int(bool(row and row['qualified']))))
        results.append(dict(shot=index + 1, labels=tags, same_pre_cue=exact, kind=group,
                            original=metrics[0], plan_gated=metrics[1]))
    return results


def attributed_summary(episodes):
    duration = np.asarray([PERIOD_S * len(episode['launcher']) for episode in episodes])
    draws = np.random.default_rng(13690).integers(len(episodes), size=(10000, len(episodes)))
    minutes = duration[draws].sum(axis=1) / 60.
    results = {}
    for name in (*STAGES, *SUBSETS):
        groups = [[row for row in ep['attribution'] if name in row['labels']] for ep in episodes]
        shots = [row for group in groups for row in group]
        keys = ('launched', 'planned', 'cue_eligible', 'touched', 'opposed', 'held', 'qualified')
        result = dict(scheduled=len(shots), contributing_tapes=sum(bool(group) for group in groups),
                      candidate_positive_increment=sum('direct_increment' in row['labels'] for row in shots),
                      exact_first_cue=sum(row['same_pre_cue'] for row in shots))
        for policy in POLICIES:
            result[policy] = {key: sum(row[policy][key] for row in shots) for key in keys}
        for outcome in ('held', 'qualified'):
            changes = np.asarray([sum(row['plan_gated'][outcome] - row['original'][outcome] for row in group)
                                  for group in groups])
            rates = changes[draws].sum(axis=1) / minutes
            result[f'paired_{outcome}'] = dict(
                gains=sum(row['plan_gated'][outcome] > row['original'][outcome] for row in shots),
                losses=sum(row['plan_gated'][outcome] < row['original'][outcome] for row in shots),
                contribution_per_scheduled_minute=float(60. * changes.sum() / duration.sum()),
                tape_bootstrap_95_per_scheduled_minute=(np.quantile(rates, [.025, .975]).tolist() if shots else None))
        results[name] = result
    return results


def validate(output, limit):
    settings = dict(seeds=list(SEEDS), policies=list(POLICIES), period_s=PERIOD_S,
                    release_policy='mobile_release', planner='stock live deadlines',
                    minimum_planned_lead_s=MIN_PLAN_LEAD_S, minimum_gate_speed_m_s=MIN_SPEED_M_S,
                    legacy_gate_speed_m_s=GATE_M_S, ramp_s=RAMP_S, strong_angle_rad=PRESHAPE_RAD,
                    front_speed_bands=[list(band) for band in SPEED_GROUPS[1:3]])
    report = json.loads(output.read_text(encoding='utf-8')) if output.exists() else dict(settings=settings, episodes=[])
    episodes = report['episodes']
    start = len(episodes)
    if report['settings'] != settings or [episode['seed'] for episode in episodes] != list(SEEDS[:start]):
        raise ValueError('Checkpoint does not match the frozen continuous mobile pairing')
    stop = len(SEEDS) if limit is None else min(start + limit, len(SEEDS))
    for index in range(start, stop):
        seed = SEEDS[index]
        tape, groups = confirmation_tape(seed)
        order = POLICIES if index % 2 == 0 else POLICIES[::-1]
        item = dict(seed=seed, launcher=tape, groups=groups, order=order, period_s=PERIOD_S)
        for policy in order:
            item[policy] = run_policy(seed, tape, policy)
        if item['original']['initial_state_sha256'] != item['plan_gated']['initial_state_sha256']:
            raise ValueError('The continuous policies started from different robot states')
        item['attribution'] = attribution(item)
        episodes.append(item)
        report.update(**summarize(episodes, 'plan_gated', 'mobile', baseline='original'),
                      attribution=attributed_summary(episodes), complete=len(episodes) == len(SEEDS))
        staging = output.with_suffix(output.suffix + '.tmp')
        staging.write_text(json.dumps(report, allow_nan=False), encoding='utf-8')
        staging.replace(output)
        print(seed, {policy: (len(item[policy]['rows']), sum(row['qualified'] for row in item[policy]['rows']),
                              item[policy]['cadence_failure']) for policy in POLICIES}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'mobile_plan_gated_confirmation.json')
    parser.add_argument('--episodes-this-run', type=int)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.episodes_this_run is not None and args.episodes_this_run < 1:
        parser.error('--episodes-this-run must be positive')
    if args.plan_only:
        for seed in SEEDS:
            tape, groups = confirmation_tape(seed)
            print(seed, len(tape), [(group, round(spec[2], 3)) for group, (_, spec) in zip(groups, tape)
                                   if group in ('horizontal', 'rising')])
        return
    validate(args.output, args.episodes_this_run)


if __name__ == '__main__':
    main()
