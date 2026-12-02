"""Pair the original arrival schedule with spaced bursts and a small grip adjustment."""

import argparse
from dataclasses import asdict, replace
from functools import partial
from itertools import groupby, permutations
import json
from math import sqrt

import numpy as np

from experiments.dual_burst import run_episode
from experiments.dual_burst_launches import _on_grid, _separate_in_flight
from experiments.dual_burst_validation import GRAVITY, PHYSICS_STEP_S
from experiments.learned_velocity_match import ROOT
from experiments.two_cart_catch import TwoCartWorld
from experiments.two_cart_conflict_launches import make_episode as make_conflict
from experiments.two_cart_launches import make_episode as make_broad
from experiments.two_cart_margin_validation import audit_trial, cluster_draws, treatment
from experiments.two_cart_validation import compare, coverage


MIN_GAP_S = .30
TARGET_XY_SCALE = .85
SECOND_PAIR_START_S = .86
COHORTS = ((10911, 'conflict'), (10951, 'broad'), (10912, 'conflict'),
           (10913, 'conflict'), (10952, 'broad'), (10914, 'conflict'))
POLICIES = ('original', 'spaced', 'thumb_pocket')
# Seeds 11011 and 11051 failed the free-flight separation check after scaling.
RANGE_COHORTS = ((11012, 'conflict'), (11052, 'broad'), (11013, 'conflict'), (11053, 'broad'))
RANGE_POLICIES = ('original', 'narrow', 'preshape')
WAVE_COHORTS = ((11111, 'conflict'), (11151, 'broad'), (11112, 'conflict'))
WAVE_POLICIES = ('original', 'waves', 'original_preshape', 'waves_preshape')
END_BUFFER_S = .45


def with_launch_times(episode, launches, timestep):
    original_last = max(launch.target_s for launch in episode.launches)
    revised_last = max(launch.target_s for launch in launches)
    duration = _on_grid(episode.duration_s + max(0., revised_last - original_last), timestep)
    return replace(episode, duration_s=duration, launches=tuple(launches))


def space_bursts(episode, minimum_gap, gravity, timestep):
    launches = []
    for _, source in groupby(episode.launches, key=lambda launch: launch.group):
        items = []
        for launch in source:
            stamp = max(launch.launch_s, items[-1].launch_s + minimum_gap) if items else launch.launch_s
            stamp = _on_grid(stamp, timestep)
            while True:
                delayed = replace(launch, launch_s=stamp, target_s=launch.target_s + stamp - launch.launch_s)
                if all(_separate_in_flight(delayed, other, gravity, timestep) for other in launches):
                    break
                if not items:
                    raise ValueError('Changing the previous burst would move the next burst start')
                stamp = _on_grid(stamp + .020, timestep)
            if launches and stamp <= launches[-1].launch_s:
                raise ValueError('A delayed burst crossed the original start of the next burst')
            items.append(delayed)
            launches.append(delayed)
    return with_launch_times(episode, launches, timestep)


def until_first_floor(launch, gravity, timestep):
    vertical = launch.velocity[2] + .5 * gravity[2] * timestep
    height = launch.position[2] - .025  # The ball center is one radius above the floor.
    flight = (-vertical - sqrt(vertical**2 - 2. * gravity[2] * height)) / gravity[2]
    return replace(launch, target_s=launch.launch_s + flight)


def stagger_second_pair(episode, gravity, timestep):
    launches = []
    previous_flights = []
    for _, source in groupby(episode.launches, key=lambda launch: launch.group):
        items = tuple(source)
        if launches and items[0].launch_s <= launches[-1].launch_s:
            raise ValueError('A delayed second pair crossed the next burst start')
        launches.extend(items[:2])
        previous_flights.extend(until_first_floor(item, gravity, timestep) for item in items[:2])
        if len(items) < 3:
            continue
        delay = max(0., _on_grid(items[0].launch_s + SECOND_PAIR_START_S - items[2].launch_s, timestep))
        while True:
            delayed = [replace(launch, launch_s=launch.launch_s + delay, target_s=launch.target_s + delay)
                       for launch in items[2:]]
            future_flights = [until_first_floor(item, gravity, timestep) for item in delayed]
            if all(_separate_in_flight(launch, old, gravity, timestep)
                   for launch in future_flights for old in previous_flights):
                launches.extend(delayed)
                previous_flights.extend(future_flights)
                break
            delay = _on_grid(delay + .020, timestep)
    return with_launch_times(episode, launches, timestep)


def narrow_targets(episode, xy_scale, gravity, timestep):
    """Translate each whole trajectory, preserving its timing, height and velocity."""
    center = np.array([.45, 0.])
    launches = []
    for launch in episode.launches:
        shift = np.r_[(xy_scale - 1.) * (np.asarray(launch.target[:2]) - center), 0.]
        item = replace(launch, position=tuple(np.asarray(launch.position) + shift),
                       target=tuple(np.asarray(launch.target) + shift))
        if any(not _separate_in_flight(item, other, gravity, timestep) for other in launches):
            raise ValueError('A narrowed launcher introduced intersecting free-flight paths')
        launches.append(item)
    return replace(episode, launches=tuple(launches))


def holding_summary(episodes, baseline, variant):
    pairs = [(a, b) for episode in episodes
             for a, b in zip(episode[baseline]['shots'], episode[variant]['shots'], strict=True)]
    return dict(assigned_delta=sum(int(b['arm'] is not None) - int(a['arm'] is not None) for a, b in pairs),
                held_gains=sum(a['held'] < b['held'] for a, b in pairs),
                held_losses=sum(a['held'] > b['held'] for a, b in pairs))


def summarize(episodes, policies, comparisons, settings):
    durations = np.array([episode['duration_s'] for episode in episodes])
    total = float(durations.sum())
    draws = cluster_draws(episodes)
    return dict(common_duration_s=total, **settings, original_geometry=coverage(episodes),
                variant_geometry=coverage([dict(episode, launcher=episode['variant_launcher']) for episode in episodes]),
                episodes=episodes,
                policies={policy: treatment([row[policy] for row in episodes], total) for policy in policies},
                paired={f'{variant}_vs_{baseline}': dict(compare(episodes, baseline, variant, durations, draws),
                                                          **holding_summary(episodes, baseline, variant))
                        for baseline, variant in comparisons})


def validate(output, cohorts=None, *, narrow=False, waves=False, start_index=0):
    from experiments.two_cart_thumb_pocket import ContactWindowArm, ThumbPocketArm

    if narrow or waves:
        from experiments.two_cart_arc_preshape import ArcPreshapeArm

    if waves:
        policies = WAVE_POLICIES
        cohorts = WAVE_COHORTS if cohorts is None else cohorts
        change = stagger_second_pair
        retention_arm = ArcPreshapeArm
        settings = dict(second_pair_start_s=SECOND_PAIR_START_S)
        comparisons = (('original', 'waves'), ('original', 'original_preshape'), ('waves', 'waves_preshape'))
    elif narrow:
        policies = RANGE_POLICIES
        cohorts = RANGE_COHORTS if cohorts is None else cohorts
        change = partial(narrow_targets, xy_scale=TARGET_XY_SCALE)
        retention_arm = ArcPreshapeArm
        settings = dict(target_xy_scale=TARGET_XY_SCALE)
        comparisons = tuple(zip(policies, policies[1:]))
    else:
        policies = POLICIES
        cohorts = COHORTS if cohorts is None else cohorts
        change = partial(space_bursts, minimum_gap=MIN_GAP_S)
        retention_arm = ThumbPocketArm
        settings = dict(requested_gap_s=MIN_GAP_S)
        comparisons = tuple(zip(policies, policies[1:]))
    episodes = []
    gravity = np.asarray(GRAVITY, dtype=float)
    orders = (list(permutations(policies)) if not waves else
              [tuple(policies[(i + offset) % 4] for offset in (0, 1, 3, 2)) for i in range(4)])
    for index, (seed, cohort) in enumerate(cohorts):
        generator = make_conflict if cohort == 'conflict' else make_broad
        original = generator(seed, gravity, PHYSICS_STEP_S)
        variant = change(original, gravity=gravity, timestep=PHYSICS_STEP_S)
        end = _on_grid(variant.duration_s + END_BUFFER_S, PHYSICS_STEP_S)
        original = replace(original, duration_s=end)
        variant = replace(variant, duration_s=end)
        order = orders[(start_index + index) % len(orders)]
        paired = dict(seed=seed, cohort=cohort, duration_s=variant.duration_s, run_order=order,
                      launcher=[asdict(launch) for launch in original.launches],
                      variant_launcher=[asdict(launch) for launch in variant.launches])
        for policy in order:
            arm_class = retention_arm if policy == policies[-1] or policy == 'original_preshape' else ContactWindowArm
            world = partial(TwoCartWorld, policy='margin', arm_class=arm_class)
            episode = original if policy in ('original', 'original_preshape') else variant
            result = run_episode(episode, 2, make_world=world)
            audit_trial(episode, result, 'margin')
            if any(row['arm'] is not None and abs(row['end_s'] - end) < 1.e-6 for row in result['shots']):
                raise ValueError('An assigned catch did not finish before the common evaluation horizon')
            paired[policy] = result
            print(f"{seed} {policy}: {sum(row['arm'] is not None for row in result['shots'])} assigned, "
                  f"{sum(row['contact_s'] is not None for row in result['shots'])} touched, "
                  f"{result['held']} held, {result['qualified']} qualified", flush=True)
        episodes.append(paired)
    report = summarize(episodes, policies, comparisons, settings)
    (ROOT / f'{output}.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--narrow', action='store_true')
    mode.add_argument('--waves', action='store_true')
    args = parser.parse_args()
    output = args.output or ('two_cart_waves_validation' if args.waves else
                             'two_cart_range_validation' if args.narrow else 'two_cart_spacing_validation')
    validate(output, narrow=args.narrow, waves=args.waves)
