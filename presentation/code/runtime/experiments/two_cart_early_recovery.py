"""Recover an arm earlier after tactile loss in the strict hold window."""

import argparse
from dataclasses import asdict, replace
from functools import partial
from itertools import combinations, permutations
import json
import math

import numpy as np

from experiments.dual_burst import CAMERA_PERIOD, HOLD_DWELL, OPEN_DURATION, run_episode
from experiments.dual_burst_launches import _on_grid
from experiments.dual_burst_validation import EPS, GRAVITY, PHYSICS_STEP_S, STABLE_HOLD_START_S
from experiments.learned_velocity_match import ROOT
from experiments.two_cart_arc_preshape import ArcPreshapeArm
from experiments.two_cart_arrival_margin import ArrivalMarginDispatcher
from experiments.two_cart_catch import TwoCartWorld
from experiments.two_cart_conflict_launches import make_episode as make_conflict
from experiments.two_cart_dispatch import earliest_ready, latest_intercept, optimistic_reach
from experiments.two_cart_intermediate_dispatch import transitions
from experiments.two_cart_launches import make_episode as make_broad
from experiments.two_cart_margin_validation import audit_trial, cluster_draws, treatment
from experiments.two_cart_spacing_validation import END_BUFFER_S, stagger_second_pair
from experiments.two_cart_validation import compare, coverage


NO_HAND_CONTACT_S = .140
INTERCEPT_LEAD_S = .12
POLICIES = ('original', 'early_recovery', 'recovery_deferral')
ORDERS = tuple(permutations(POLICIES))
COHORTS = ((11511, 'conflict'), (11551, 'broad'), (11512, 'conflict'),
           (11513, 'conflict'), (11552, 'broad'), (11514, 'conflict'))


class EarlyRecoveryArm(ArcPreshapeArm):
    """Advance the normal opening only after sustained tactile evidence of loss."""

    def assign(self, flight, offer, now):
        super().assign(flight, offer, now)
        self.first_absent_s = None

    def measure(self, now, collision):
        task = self.task
        super().measure(now, collision)
        if task is None or self.task is not task or self.release_at is None:
            return
        row = task.row
        touch = row['contact_s']
        if touch is None:
            return
        if self.touched & self.view.world_hand_geoms:
            self.first_absent_s = None
            return
        if self.first_absent_s is None:
            self.first_absent_s = now
        if now >= self.release_at - EPS:
            return
        start = max(self.first_absent_s, touch + STABLE_HOLD_START_S)
        next_tick = now + self.model.opt.timestep
        if next_tick - start < NO_HAND_CONTACT_S - EPS or next_tick >= self.release_at - EPS:
            return
        if self.continuous_hold:
            raise ValueError('Early recovery would interrupt a still-viable strict hold')
        row['early_recovery'] = dict(
            first_absent_s=self.first_absent_s, absence_window_s=start,
            decision_s=next_tick, previous_release_s=self.release_at,
            strict_hold_lost=True,
        )
        self.release_at = next_tick
        row['release_s'] = next_tick


class RecoveryAwareDispatcher(ArrivalMarginDispatcher):
    """Keep a seen ball pending while a measured hand gap can free an arm."""

    def __init__(self):
        super().__init__()
        self._occupied_context = None

    def decide_remaining(self, data, now, candidates, arms, flights):
        windows = []
        for arm in arms:
            if arm.task is None or arm.release_at is None or arm.first_absent_s is None:
                continue
            row = arm.task.row
            touch = row['contact_s']
            if touch is None or arm.touched & arm.view.world_hand_geoms:
                continue
            start = max(arm.first_absent_s, touch + STABLE_HOLD_START_S)
            previous_release = touch + HOLD_DWELL
            triggered = 'early_recovery' in row
            release = arm.release_at if triggered else max(now, start + NO_HAND_CONTACT_S)
            if release >= previous_release - EPS:
                continue
            ready = max(now + CAMERA_PERIOD, CAMERA_PERIOD * math.ceil((release + OPEN_DURATION - EPS) / CAMERA_PERIOD))
            if ready >= earliest_ready(arm, now) - EPS:
                continue
            windows.append((arm, dict(recovery_ball_id=row['id'], recovery_contact_s=touch,
                                      no_hand_since_s=arm.first_absent_s, absence_window_s=start,
                                      estimated_release_s=release, earliest_recovered_camera_s=ready,
                                      already_triggered=triggered)))
        self._occupied_context = data, windows
        try:
            super().decide_remaining(data, now, candidates, arms, flights)
        finally:
            self._occupied_context = None

    def abandon(self, flight, now, reason, **details):
        if reason == 'arms_occupied' and self._occupied_context is not None:
            data, windows = self._occupied_context
            deadline = latest_intercept(flight.track.estimate)
            for arm, recovery in windows:
                ready = recovery['earliest_recovered_camera_s']
                if (deadline is not None and ready + INTERCEPT_LEAD_S <= deadline + EPS
                        and optimistic_reach(data, now, arm, flight.track, ready_s=ready)):
                    self.log(flight, now, 'deferred', 'awaiting_observed_recovery', arm.index,
                             tracked_deadline_s=deadline, **recovery)
                    return
        super().abandon(flight, now, reason, **details)


def audit_recovery(result, *, active):
    for row in result['shots']:
        decision = row.get('early_recovery')
        if decision is None:
            continue
        touch = row['contact_s']
        start = decision['absence_window_s']
        now = decision['decision_s']
        if (not active or touch is None or touch < row['assignment_s'] - EPS
                or start < max(decision['first_absent_s'], touch + STABLE_HOLD_START_S) - EPS
                or now - start < NO_HAND_CONTACT_S - EPS
                or abs(decision['previous_release_s'] - touch - HOLD_DWELL) > EPS
                or not now < decision['previous_release_s']
                or abs(row['release_s'] - now) > EPS or row['end_s'] < now - EPS
                or row['qualified'] or row['held'] or not decision['strict_hold_lost']):
            raise ValueError('Early-recovery telemetry disagrees with the tactile gate or unchanged hold score')


def audit_deferral(result, *, active):
    rows = {row['id']: row for row in result['shots']}
    for row in rows.values():
        for event in row.get('decision_log', ()):
            if event['reason'] != 'awaiting_observed_recovery':
                continue
            old = rows[event['recovery_ball_id']]
            now, arm = event['time_s'], event['arm']
            touch, gap = event['recovery_contact_s'], event['no_hand_since_s']
            start, release = event['absence_window_s'], event['estimated_release_s']
            ready = event['earliest_recovered_camera_s']
            if (not active or event['state'] != 'deferred' or old is row or arm != old['arm']
                    or old['contact_s'] != touch or not touch <= gap < now or now >= old['end_s'] + EPS
                    or abs(start - max(gap, touch + STABLE_HOLD_START_S)) > EPS
                    or release >= touch + HOLD_DWELL - EPS
                    or ready < max(now + CAMERA_PERIOD, release + OPEN_DURATION) - EPS
                    or event['tracked_deadline_s'] < ready + INTERCEPT_LEAD_S - EPS):
                raise ValueError('A recovery deferral used unobserved evidence or lacked a clearing window')
            if event['already_triggered']:
                if abs(old['early_recovery']['decision_s'] - release) > EPS or release > now + EPS:
                    raise ValueError('A recovery deferral used opening before its measured trigger')
            elif abs(release - max(now, start + NO_HAND_CONTACT_S)) > EPS:
                raise ValueError('A recovery deferral used earlier availability than observed evidence permitted')
            if any(assignment.get('arm') == arm and assignment['state'] in ('assigned', 'reassigned')
                   and now <= assignment['time_s'] < old['end_s'] - EPS
                   for assignment in row['decision_log']):
                raise ValueError('An assignment reached a recovering arm before ordinary availability')


def earlier_assignments(episodes, baseline, variant):
    """Find causal assignments occurring during the extra readiness window."""
    records = []
    for episode in episodes:
        original, candidate = (episode[policy]['shots'] for policy in (baseline, variant))
        before = {row['id']: row for row in original}
        for dropped in candidate:
            event = dropped.get('early_recovery')
            if event is None:
                continue
            arm = dropped['arm']
            nominal = before[dropped['id']]
            if nominal['arm'] != arm or nominal['contact_s'] is None:
                continue
            early_end, original_end = dropped['end_s'], nominal['end_s']
            if early_end >= original_end - EPS:
                continue
            attempts = [(decision['time_s'], row) for row in candidate for decision in row.get('decision_log', ())
                        if decision['state'] in ('assigned', 'reassigned') and decision.get('arm') == arm
                        and early_end - EPS <= decision['time_s'] < original_end - EPS]
            if not attempts:
                continue
            stamp, new = min(attempts, key=lambda item: item[0])
            retained = new['arm'] == arm and abs(new['assignment_s'] - stamp) <= EPS
            records.append(dict(
                seed=episode['seed'], arm=arm, dropped_ball_id=dropped['id'], assigned_ball_id=new['id'],
                assignment_s=stamp, readiness_gain_s=original_end - early_end,
                retained_by_same_arm=retained, held_on_arm=bool(retained and new['held']),
                qualified_on_arm=bool(retained and new['qualified']),
            ))
    return records


def deferral_outcomes(episodes):
    records = []
    for episode in episodes:
        without = {row['id']: row for row in episode['early_recovery']['shots']}
        rows = {row['id']: row for row in episode['recovery_deferral']['shots']}
        for row in rows.values():
            events = [event for event in row.get('decision_log', ()) if event['reason'] == 'awaiting_observed_recovery']
            if not events:
                continue
            record = dict(seed=episode['seed'], ball_id=row['id'], events=events, baseline_reason=without[row['id']]['reason'],
                          baseline_abandonment=without[row['id']].get('abandoned_reason'), assigned_arm=row['arm'],
                          contacted=row['contact_s'] is not None, held=bool(row['held']), qualified=bool(row['qualified']))
            record['assigned_to_recovered_arm'] = any(
                row['arm'] == event['arm'] and 'early_recovery' in rows[event['recovery_ball_id']]
                and rows[event['recovery_ball_id']]['end_s'] <= row['assignment_s'] + EPS
                for event in events)
            records.append(record)
    return records


def write_checkpoint(path, result):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def validate(output, cohorts=COHORTS):
    checkpoint_dir = ROOT / f'{output}_checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    gravity = np.asarray(GRAVITY, dtype=float)
    episodes = []
    for seed, cohort in cohorts:
        launcher = make_conflict if cohort == 'conflict' else make_broad
        episode = stagger_second_pair(launcher(seed, gravity, PHYSICS_STEP_S), gravity, PHYSICS_STEP_S)
        end = _on_grid(episode.duration_s + END_BUFFER_S, PHYSICS_STEP_S)
        episode = replace(episode, duration_s=end)
        order = ORDERS[COHORTS.index((seed, cohort))]
        paired = dict(seed=seed, cohort=cohort, duration_s=end, run_order=order,
                      launcher=[asdict(launch) for launch in episode.launches])
        for policy in order:
            path = checkpoint_dir / f'{seed}_{policy}.json'
            active = policy != 'original'
            deferral = policy == 'recovery_deferral'
            if path.exists():
                result = json.loads(path.read_text(encoding='utf-8'))
            else:
                arm = EarlyRecoveryArm if active else ArcPreshapeArm
                dispatcher = RecoveryAwareDispatcher() if deferral else None
                result = run_episode(episode, 2, make_world=partial(TwoCartWorld, policy='margin', arm_class=arm,
                                                                     dispatcher=dispatcher))
                result['early_recovery_enabled'] = active
                result['recovery_deferral_enabled'] = deferral
            audit_trial(episode, result, 'margin')
            audit_recovery(result, active=active)
            audit_deferral(result, active=deferral)
            if (result['early_recovery_enabled'], result['recovery_deferral_enabled']) != (active, deferral):
                raise ValueError('The checkpoint used the wrong release policy')
            if any(row['arm'] is not None and abs(row['end_s'] - end) < EPS for row in result['shots']):
                raise ValueError('A catch did not finish before the common evaluation horizon')
            if not path.exists():
                write_checkpoint(path, result)
            paired[policy] = result
            rows = result['shots']
            wait = sum(any(event['reason'] == 'awaiting_observed_recovery' for event in row.get('decision_log', ()))
                       for row in rows)
            print(f"{seed} {policy}: {sum(row['arm'] is not None for row in rows)} assigned, "
                  f"{result['held']} held, {result['qualified']} qualified, "
                  f"{sum('early_recovery' in row for row in rows)} early releases, {wait} deferred", flush=True)
        episodes.append(paired)
    durations = np.asarray([episode['duration_s'] for episode in episodes])
    total = float(durations.sum())
    releases = {policy: [row['early_recovery'] for episode in episodes for row in episode[policy]['shots']
                         if 'early_recovery' in row] for policy in POLICIES}
    draws = cluster_draws(episodes)
    pairs = tuple(combinations(POLICIES, 2))
    report = dict(
        seeds=[ep['seed'] for ep in episodes], launch_schedule='split_wave', duration_s=total,
        launch_geometry=coverage(episodes), episodes=episodes,
        paired_counts={f'{a}_vs_{b}': transitions(episodes, a, b) for a, b in pairs},
        paired_qualified={f'{a}_vs_{b}': compare(episodes, a, b, durations, draws) for a, b in pairs},
        policies={policy: treatment([ep[policy] for ep in episodes], total) for policy in POLICIES},
        minimum_absence_s=NO_HAND_CONTACT_S, counting_after_s=STABLE_HOLD_START_S,
        releases_advanced={policy: len(events) for policy, events in releases.items()},
        release_advance_s={policy: [event['previous_release_s'] - event['decision_s'] for event in events]
                           for policy, events in releases.items()},
        earlier_assignments={policy: earlier_assignments(episodes, 'original', policy) for policy in POLICIES[1:]},
        deferral_outcomes=deferral_outcomes(episodes),
    )
    write_checkpoint(ROOT / f'{output}.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='two_cart_early_recovery_validation')
    parser.add_argument('--seeds', nargs='+', type=int)
    args = parser.parse_args()
    cohorts = COHORTS
    if args.seeds:
        selected = set(args.seeds)
        if not selected <= {seed for seed, _ in COHORTS} or len(selected) != len(args.seeds):
            parser.error('seeds must be unique members of the frozen validation cohort')
        cohorts = tuple(item for item in COHORTS if item[0] in selected)
    validate(args.output, cohorts)
