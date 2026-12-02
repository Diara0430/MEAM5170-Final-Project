"""Opt-in two-cart interception from delayed, unlabelled camera points."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from controllers.anonymous_ball_tracker import AnonymousBallTracker
from controllers.anonymous_catch_admission import (
    CONTACT_RADIUS_M, CONTACT_SEPARATION_M, MAX_OBSERVATION_AGE_S, CatchAdmission, Touch,
)
from controllers.reserved_ball_continuity import ReservedBallContinuity
from experiments.dual_burst import CAMERA_PERIOD, RELEASE_RECOVERY_WINDOW
from experiments.dual_burst_validation import violations
from experiments.learned_velocity_match import ROOT
from experiments.two_cart_arm_continuity import ContinuityArm
from experiments.two_cart_catch import TwoCartWorld
from experiments.two_cart_conflict_launches import make_episode
from experiments.two_cart_dispatch import path_clearance
from experiments.two_cart_reassign_validation import _audit_events
from scene_setup.dual_mobile_scene import launch_ball
from scene_setup.two_cart_scene import CART_CLEARANCE_M


EPS = 1.e-8
CAMERA_LATENCY_S = .020
CAMERA_NOISE_M = .001


@dataclass
class LogicalFlight:
    # The scheduler's existing `spec.index` represents a local reservation
    # key here. It never indexes the physics balls.
    spec: SimpleNamespace
    track: object
    row: dict
    assigned: bool = False
    blocked: bool = False
    dropped: bool = False
    predicted: np.ndarray | None = None
    abandoned: bool = False


@dataclass(frozen=True)
class PhysicalTouch:
    slot: int
    point: np.ndarray


@dataclass(frozen=True)
class CameraProfile:
    noise_m: float
    dropout: float

    def __post_init__(self):
        if not np.isfinite([self.noise_m, self.dropout]).all() or self.noise_m < 0. or not 0. <= self.dropout < 1.:
            raise ValueError('Expected nonnegative camera noise and dropout in [0, 1)')


class SimulatedSensors:
    """Project coordinates to anonymous camera points and keep tactile handles private."""

    def __init__(self, world, seed, profile=None):
        self.world = world
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 471]))
        self.profile = profile

    def camera(self, now, evaluation):
        xyz = self.world.data.qpos[self.world.ball_xyz]
        visible = ((np.max(np.abs(xyz[:, :2]), axis=1) < 3.5)
                   & (xyz[:, 2] > .035) & (xyz[:, 2] < 3.5))
        if self.profile is None:
            slots = np.flatnonzero(visible)
            slots = slots[self.rng.permutation(len(slots))]
            points = xyz[slots] + self.rng.normal(0., CAMERA_NOISE_M, (len(slots), 3))
        else:
            # Draw for every private slot each camera tick. Visibility or an
            # earlier catch cannot shift the paired noise and dropout tape.
            dropout_draws, order_draws = self.rng.random((2, len(xyz)))
            noise = self.rng.standard_normal(xyz.shape) * self.profile.noise_m
            slots = np.flatnonzero(visible & (dropout_draws >= self.profile.dropout))
            slots = slots[np.argsort(order_draws[slots])]
            points = xyz[slots] + noise[slots]
        evaluation.camera_capture(now, slots)
        return points

    def contacts(self):
        """Only expose a physical handle for a projectile in actual hand contact."""
        world = self.world
        per_arm = [dict() for _ in world.arms]
        for contact in world.data.contact:
            ball = world.geom_ball.get(contact.geom1)
            other = contact.geom2
            if ball is None:
                ball, other = world.geom_ball.get(contact.geom2), contact.geom1
            arm = world.hand_owners.get(other)
            if arm is not None and ball is not None and contact.dist <= 0.:
                per_arm[arm].setdefault(ball, []).append(contact.pos.copy())
        return [[PhysicalTouch(slot, np.mean(points, axis=0)) for slot, points in hits.items()]
                for hits in per_arm]


def choose_touch(own_key, predictions, contacts, claimed):
    """Bind only a geometrically consistent, unambiguous physical hand contact."""
    if own_key not in predictions:
        return None, 'unconfirmed_expected_track'
    scored = sorted(((float(np.linalg.norm(predictions[own_key] - item.point)), item)
                     for item in contacts if item.slot not in claimed), key=lambda entry: entry[0])
    if not scored:
        return None, 'already_consumed_projectile'
    distance, best = scored[0]
    if distance > CONTACT_RADIUS_M:
        return None, 'contact_outside_expected_track'
    if len(scored) > 1 and scored[1][0] - distance < CONTACT_SEPARATION_M:
        return None, 'ambiguous_physical_contact'
    rivals = [np.linalg.norm(position - best.point) for key, position in predictions.items() if key != own_key]
    if rivals and distance + CONTACT_SEPARATION_M > min(rivals):
        return None, 'ambiguous_or_different_track'
    return best, None


def previous_catch_tap_check(contacts, previous_slot, expected_point, time_since_assignment):
    """Recognize a separated tap from the same arm's previous completed catch."""
    if not contacts or previous_slot is None or any(hit.slot != previous_slot for hit in contacts):
        return 'not_most_recent_completed_catch', None
    if expected_point is None:
        return 'unconfirmed_current_track', None
    distances = [float(np.linalg.norm(expected_point - hit.point)) for hit in contacts]
    if not np.isfinite(distances).all():
        return 'invalid_contact_geometry', None
    separation = min(distances)
    if 0. <= time_since_assignment <= 2. * CAMERA_PERIOD + EPS:
        return ('eligible' if separation > CONTACT_RADIUS_M else 'inside_current_contact_radius'), separation
    return 'outside_assignment_window', separation


class AnonymousArm(ContinuityArm):
    def assign(self, flight, offer, now):
        self.sensed_slot = None
        super().assign(flight, offer, now)

    def physical_ball_slot(self):
        return self.sensed_slot if self.task is not None else None

    def finish(self, now):
        if self.sensed_slot is not None:
            self.previous_tactile_slot = self.sensed_slot
            if self.world.shadow_previous_tactile:
                self.previous_tactile_finish_s = now
                self.previous_tactile_detached_s = self.detached_since
                self.previous_recovery_timed_out = (self.release_at is not None
                    and now >= self.release_at + RELEASE_RECOVERY_WINDOW - EPS)
        super().finish(now)

    def cancel_approach(self, now, reason):
        if self.task is None or self.release_at is not None or self.task.blocked:
            return
        self.task.row.update(precontact_stop_s=now, precontact_stop_reason=reason)
        self.task.predicted = None
        self.task.dropped = True
        self.pending = None
        self.tracker.touched = True
        self.release_at = now
        self.task.row['release_s'] = now

    def measure(self, now, collision):
        world = self.world
        if (self.task is not None and self.sensed_slot is None and self.release_at is None
                and world.tactile_readings[self.index]):
            available = float(world.data.time)
            key = self.task.spec.index
            readings = world.tactile_readings[self.index]
            predictions = world.predictions_at(available)
            contact, failure = choose_touch(key, predictions, readings, world.claimed_slots)
            if contact is None:
                event = dict(available_s=available, arm=self.index, track_id=key, reason=failure,
                             physical_contacts=[hit.slot for hit in readings])
                eligible = False
                if (failure == 'already_consumed_projectile'
                        and (world.ignore_previous_tactile or world.shadow_previous_tactile)):
                    expected = predictions.get(key)
                    last = getattr(self, 'previous_tactile_slot', None)
                    age = available - self.task.row['assignment_s']
                    guard_reason, separation = previous_catch_tap_check(readings, last, expected, age)
                    eligible = guard_reason == 'eligible'
                    if world.shadow_previous_tactile:
                        world.previous_tactile_shadow.append(dict(
                            event, would_ignore=eligible, guard_reason=guard_reason,
                            previous_physical_slot=last,
                            previous_assignment_end_s=getattr(self, 'previous_tactile_finish_s', None),
                            previous_detached_since_s=getattr(self, 'previous_tactile_detached_s', None),
                            previous_recovery_timed_out=getattr(self, 'previous_recovery_timed_out', None),
                            assignment_age_s=age, predicted_intercept_s=self.task.row.get('predicted_intercept_s'),
                            projected_ball_m=expected.tolist() if expected is not None else None,
                            tactile_points_m=[hit.point.tolist() if np.isfinite(hit.point).all() else None
                                              for hit in readings],
                            minimum_separation_m=separation, contact_radius_m=CONTACT_RADIUS_M,
                            assignment_window_s=2. * CAMERA_PERIOD))
                if world.ignore_previous_tactile and eligible:
                    world.ignored_previous_touches.append(event)
                else:
                    world.rejected_touches.append(event)
                    self.cancel_approach(available, failure)
            else:
                self.sensed_slot = contact.slot
                world.claimed_slots.add(contact.slot)
                self.task.row.update(bound_physical_slot=contact.slot, binding_s=available,
                                     tactile_point=contact.point.tolist())
        super().measure(now, collision)


class AnonymousWorld(TwoCartWorld):
    def __init__(self, ball_count, *, camera_noise_m=CAMERA_NOISE_M, tracker_factory=AnonymousBallTracker,
                 ignore_previous_tactile=False, shadow_previous_tactile=False):
        super().__init__(2, ball_count, policy='margin', arm_class=AnonymousArm)
        self.camera_tracker = tracker_factory(self.model.opt.gravity, latency_s=CAMERA_LATENCY_S,
                                              noise_m=camera_noise_m)
        self.admission = CatchAdmission()
        self.logical_flights = {}
        self.logical_offset = ball_count + 1
        self.pending_touch_points = []
        self.tactile_readings = [[], []]
        self.tactile_seen = set()
        self.claimed_slots = set()
        self.rejected_touches = []
        self.ignore_previous_tactile = ignore_previous_tactile
        self.ignored_previous_touches = []
        self.shadow_previous_tactile = shadow_previous_tactile
        self.previous_tactile_shadow = []
        self.hand_owners = {geom: arm.index for arm in self.arms for geom in arm.view.world_hand_geoms}
        self.max_concurrent = 0
        self.had_candidates = set()

    def predictions_at(self, now):
        return {self.logical_offset + key: track.estimate.at(now)[0]
                for key, track in self.camera_tracker.ready_tracks().items()
                if now - track.frames[-1][0] <= MAX_OBSERVATION_AGE_S + EPS}

    def latch_tactile(self, available_s, readings):
        self.tactile_readings = readings
        for arm_readings in readings:
            for hit in arm_readings:
                if hit.slot not in self.tactile_seen:
                    self.tactile_seen.add(hit.slot)
                    self.pending_touch_points.append(Touch(available_s, hit.point))

    def camera_tick(self, now, points):
        if isinstance(self.camera_tracker, ReservedBallContinuity):
            self.camera_tracker.set_reservations(
                arm.task.row['camera_track_id'] for arm in self.arms
                if arm.task is not None and not arm.task.blocked and not arm.task.dropped and arm.release_at is None)
        self.camera_tracker.capture(now, points)
        delivered = self.camera_tracker.advance(now)
        tracks = self.camera_tracker.live_tracks()
        decisions = self.admission.evaluate(now, tracks, self.pending_touch_points)
        self.pending_touch_points.clear()
        for camera_id, track in tracks.items():
            key = self.logical_offset + camera_id
            if track.estimate is not None and key not in self.logical_flights:
                row = dict(id=key, camera_track_id=camera_id, first_observation_s=track.first_observation[0],
                           last_observation_s=track.frames[-1][0], forecast_s=track.first_estimate.time,
                           first_prediction_frames=len(track.frames), first_admission_s=None,
                           assignment_s=None, arm=None, plan_s=None,
                           contact_s=None, release_s=None, end_s=None, qualified=0, held=0, peak_accel=None,
                           arm_collision=False, qp_overruns=0, drift_m=0., cross_ball_contact_steps=0,
                           busy_at_forecast=all(arm.task is not None for arm in self.arms))
                self.logical_flights[key] = LogicalFlight(SimpleNamespace(index=key), track, row)
        for arm in self.arms:
            task = arm.task
            if task is None or task.blocked or arm.release_at is not None:
                continue
            key = task.row['camera_track_id']
            reason = decisions.get(key)
            if key not in tracks or reason in ('stale_observation', 'near_floor_history', 'tactile_exclusion'):
                arm.cancel_approach(now, reason or 'track_expired')
            elif task.track.estimate is None:
                arm.cancel_approach(now, 'track_invalidated')
        candidates = {}
        for camera_id, decision in decisions.items():
            key = self.logical_offset + camera_id
            flight = self.logical_flights[key]
            if decision == 'admitted' and not (flight.assigned or flight.abandoned):
                if flight.row['first_admission_s'] is None:
                    flight.row['first_admission_s'] = now
                candidates[key] = flight.track
        self.had_candidates.update(candidates)
        self.schedule(now, candidates, self.logical_flights)
        self.max_concurrent = max(self.max_concurrent, sum(arm.task is not None for arm in self.arms))
        return delivered

    def refine_routes(self, now):
        # A dropped camera track may leave a previously checked cart route
        # active while the arm stops. Never recalculate that route from a
        # stale or invalid ball prediction.
        for arm in self.arms:
            if arm.task is None or arm.release_at is not None or arm.task.track.estimate is None:
                continue
            old = arm.cart.path
            arm.cart.refine(now, [arm])
            if arm.cart.path is not old and path_clearance([cart.path for cart in self.carts], now) < CART_CLEARANCE_M + .015:
                arm.cart.path = old
                arm.base.goal = old.goal + arm.view.offset_xy
                arm.task.row['cart_goal'] = old.goal.tolist()
                self.route_corrections_blocked += 1


class IdentityEvaluation:
    """Use private sensor labels strictly to score what the controllers did."""

    def __init__(self, *, capture_reference=None, full_audit=False):
        self.pending = {}
        self.evidence = {}
        self.assignment_evidence = {}
        self.bound_evidence = {}
        self.capture_reference = capture_reference
        self.full_audit = full_audit
        self.camera_frames = []
        self.physical_contacts = {}
        self.delivered_observations = {}
        self.stage_sources = {stage: {} for stage in ('forecast_s', 'first_admission_s', 'first_assignment_s')}
        self.stage_seen = {stage: set() for stage in self.stage_sources}
        self.camera_continuations = []

    def camera_capture(self, stamp, slots):
        sources = tuple(map(int, slots))
        self.pending[stamp] = sources
        if self.capture_reference is not None:
            self.capture_reference(stamp, sources)

    def evaluate_deliveries(self, delivered):
        for frame in delivered:
            sources = self.pending.pop(frame.captured_s)
            if frame.available_s + EPS < frame.captured_s + CAMERA_LATENCY_S:
                raise ValueError('A camera frame was delivered before its latency elapsed')
            if self.full_audit:
                self.camera_frames.append((frame.captured_s, frame.available_s, sources, frame.matches, frame.continued))
            for label, key in zip(sources, frame.matches, strict=True):
                if self.full_audit:
                    self.delivered_observations.setdefault(label, []).append((frame.captured_s, frame.available_s))
                    if key in frame.continued:
                        prior = self.evidence.get(key, {})
                        expected = next(iter(prior)) if len(prior) == 1 else None
                        self.camera_continuations.append((frame.captured_s, frame.available_s, key, expected, label))
                if key is not None:
                    self.evidence.setdefault(key, Counter())[label] += 1

    def note_tactile(self, time, by_arm):
        for arm, hits in enumerate(by_arm):
            for hit in hits:
                self.physical_contacts.setdefault(hit.slot, {}).setdefault(arm, time)

    def note_bindings(self, rows):
        for row in rows:
            if row.get('bound_physical_slot') is not None and row['id'] not in self.bound_evidence:
                self.bound_evidence[row['id']] = self.evidence[row['camera_track_id']].copy()
                if self.full_audit and self.physical_contacts[row['bound_physical_slot']][row['arm']] > row['binding_s'] + EPS:
                    raise ValueError('An assigned track bound a projectile before that arm touched it')

    def note_camera_stages(self, flights):
        for flight in flights:
            row = flight.row
            if row.get('first_assignment_s') is not None and row['id'] not in self.assignment_evidence:
                self.assignment_evidence[row['id']] = self.evidence[row['camera_track_id']].copy()
            if self.full_audit:
                evidence = self.evidence[row['camera_track_id']]
                for stage, seen in self.stage_seen.items():
                    stamp = row.get(stage)
                    if stamp is None or row['id'] in seen:
                        continue
                    seen.add(row['id'])
                    if len(evidence) == 1:
                        slot = next(iter(evidence))
                        self.stage_sources[stage].setdefault(slot, stamp)

    def produce(self, rows, launch_indices):
        comparisons = []
        for row in rows:
            slot = row.get('bound_physical_slot')
            if slot is None:
                continue
            evidence = self.bound_evidence[row['id']]
            if len(evidence) == 1:
                expected = next(iter(evidence))
                result = 'matched' if expected == slot else 'wrong_projectile'
            else:
                expected, result = None, 'mixed_camera_identity'
            comparisons.append(dict(track_id=row['id'], expected_launch_id=launch_indices[expected]
                if expected is not None else None, actual_launch_id=launch_indices[slot], result=result,
                held=bool(row['held']), qualified=bool(row['qualified']), binding_s=row['binding_s'],
                camera_evidence={launch_indices[key]: count for key, count in evidence.items()}))
        return comparisons

    def assigned_sources(self, launch_indices):
        sources = {launch_indices[next(iter(evidence))] for evidence in self.assignment_evidence.values()
                   if len(evidence) == 1}
        return sorted(sources)

    def exposure_report(self, episode, launch_indices, bindings):
        by_index = {launch.index: launch for launch in episode.launches}
        by_bound = {item['actual_launch_id']: item for item in bindings}
        samples = []
        for slot, index in sorted(launch_indices.items(), key=lambda item: item[1]):
            launch = by_index[index]
            by_arm = self.physical_contacts.get(slot, {})
            first_touch = min(by_arm.values(), default=None)
            cutoff = launch.target_s if first_touch is None else min(launch.target_s, first_touch)
            observed = self.delivered_observations.get(slot, ())
            if observed and observed[0][0] < launch.launch_s - EPS:
                raise ValueError('An unlaunched projectile generated a visible camera sample')
            stages = {stage: sources.get(slot) for stage, sources in self.stage_sources.items()}
            bound = by_bound.get(index)
            samples.append(dict(id=index, first_capture_s=observed[0][0] if observed else None,
                first_delivery_s=observed[0][1] if observed else None,
                pre_nominal_delivered=int(sum(delivery <= cutoff + EPS for _, delivery in observed)),
                nominal_or_first_touch_s=cutoff, first_touch_s=first_touch, touch_by_arm_s=by_arm,
                binding_s=bound['binding_s'] if bound else None, binding_result=bound['result'] if bound else None,
                identity_confirmed_held=bool(bound and bound['result'] == 'matched' and bound['held']),
                identity_confirmed_qualified=bool(bound and bound['result'] == 'matched' and bound['qualified']),
                **stages))
        frames = [dict(captured_s=capture, available_s=available,
                       launch_ids=[launch_indices[source] for source in sources], local_ids=matches,
                       continued_local_ids=continued)
                  for capture, available, sources, matches, continued in self.camera_frames]
        continuations = [dict(captured_s=capture, available_s=available, camera_track_id=key,
                              expected_launch_id=launch_indices[expected] if expected is not None else None,
                              detected_launch_id=launch_indices[detected],
                              result='mixed_prior_evidence' if expected is None
                              else 'matched' if expected == detected else 'wrong_source')
                         for capture, available, key, expected, detected in self.camera_continuations]
        return dict(exposure=samples, camera_timeline=frames,
                    camera_continuations=continuations,
                    undelivered_capture_times_s=list(self.pending),
                    mixed_camera_tracks=sum(len(item) != 1 for item in self.evidence.values()),
                    mixed_assignments=sum(len(item) != 1 for item in self.assignment_evidence.values()))


def audit_rows(rows, duration_s, timestep):
    by_id = {row['id']: row for row in rows}
    bound = set()
    for row in rows:
        _audit_events(row, by_id, duration_s, 2)
        forecast = row['forecast_s']
        if (row['first_prediction_frames'] < 4 or
                row['first_observation_s'] > row['last_observation_s'] or
                row['last_observation_s'] + CAMERA_LATENCY_S > forecast + EPS):
            raise ValueError('A control track lacks four delivered camera frames')
        admission, first = row['first_admission_s'], row.get('first_assignment_s')
        assignment, plan = row['assignment_s'], row['plan_s']
        if ((admission is not None and admission < forecast - EPS)
                or (first is not None and (admission is None or first < admission - EPS))
                or (assignment is not None and (first is None or assignment < first - EPS))
                or (plan is not None and (assignment is None or plan < assignment - EPS))):
            raise ValueError('A controller moved before observed assignment')
        request = row.get('cart_request_s')
        if request is not None and (assignment is None or request < assignment - EPS):
            raise ValueError('A cart route predates its observed assignment')
        slot, contact = row.get('bound_physical_slot'), row['contact_s']
        if (slot is None) != (contact is None) or (slot is not None and
                (slot in bound or assignment is None or contact < assignment - EPS
                 or abs(row['binding_s'] - contact - timestep) > EPS)):
            raise ValueError('A projectile may bind once and only on delivered physical touch')
        if slot is not None:
            bound.add(slot)
        if bool(row['qualified']) != bool(row['held'] and not violations(row)):
            raise ValueError('Qualified count disagrees with the existing seven-axis audit')


def run_closed_loop(episode, *, camera_profile=None, association_reference_factory=None, full_audit=False,
                    ignore_previous_tactile=False, recover_missed_camera_frame=False,
                    shadow_previous_tactile=False):
    count = len(episode.launches)
    noise_m = CAMERA_NOISE_M if camera_profile is None else camera_profile.noise_m
    if recover_missed_camera_frame and association_reference_factory is not None:
        raise ValueError('The anonymous continuation and labelled reference are different association policies')
    tracker_factory = association_reference_factory or AnonymousBallTracker
    if recover_missed_camera_frame:
        tracker_factory = partial(ReservedBallContinuity, camera_period_s=CAMERA_PERIOD)
    world = AnonymousWorld(count, camera_noise_m=noise_m,
                           tracker_factory=tracker_factory,
                           ignore_previous_tactile=ignore_previous_tactile,
                           shadow_previous_tactile=shadow_previous_tactile)
    sensors = SimulatedSensors(world, episode.seed, camera_profile)
    capture_reference = None if association_reference_factory is None else world.camera_tracker.record_sources
    evaluation = IdentityEvaluation(capture_reference=capture_reference, full_audit=full_audit)
    dt = world.model.opt.timestep
    camera_steps = round(CAMERA_PERIOD / dt)
    physical_order = np.random.default_rng(np.random.SeedSequence([episode.seed, 394])).permutation(count)
    starts, launch_indices = {}, {}
    for slot, launch in zip(map(int, physical_order), episode.launches, strict=True):
        starts.setdefault(round(launch.launch_s / dt), []).append((slot, launch.position, launch.velocity))
        launch_indices[slot] = launch.index
    steps = round(episode.duration_s / dt)
    for step in range(steps):
        now = float(world.data.time)
        for slot, position, velocity in starts.get(step, ()):
            launch_ball(world.model, world.data, slot, position, velocity)
        if step % camera_steps == 0:
            cloud = sensors.camera(now, evaluation)
            evaluation.evaluate_deliveries(world.camera_tick(now, cloud))
            evaluation.note_camera_stages(world.logical_flights.values())
        for cart in world.carts:
            cart.command(world.data, now)
        for arm in world.arms:
            arm.command(now, (step - arm.index * (camera_steps // 2)) % camera_steps == 0)
        mujoco.mj_step(world.model, world.data)
        mujoco.mj_kinematics(world.model, world.data)
        collision = world.read_contacts()
        available = float(world.data.time)
        readings = sensors.contacts()
        world.latch_tactile(available, readings)
        if full_audit:
            evaluation.note_tactile(available, readings)
        for arm in world.arms:
            arm.measure(now, collision)
        evaluation.note_bindings([arm.task.row for arm in world.arms if arm.task is not None])

    end = float(world.data.time)
    for arm in world.arms:
        if arm.task is not None:
            arm.finish(end)
    extra = world.finish_episode(end, world.logical_flights.values())
    rows = [flight.row for flight in world.logical_flights.values()]
    for flight in world.logical_flights.values():
        if not flight.assigned:
            flight.row.update(reason='abandoned' if flight.abandoned else 'unassigned',
                              end_s=flight.row['end_s'] if flight.row['end_s'] is not None else end)
    audit_rows(rows, end, dt)
    bindings = evaluation.produce(rows, launch_indices)
    credited = sum(event['result'] == 'matched' and event['qualified'] for event in bindings)
    if full_audit:
        extra.update(evaluation.exposure_report(episode, launch_indices, bindings))
        for touch in (*world.rejected_touches, *world.ignored_previous_touches, *world.previous_tactile_shadow):
            touch['physical_launch_ids'] = [launch_indices[slot] for slot in touch['physical_contacts']]
        for shadow in world.previous_tactile_shadow:
            shadow['previous_launch_id'] = launch_indices.get(shadow['previous_physical_slot'])
    if ignore_previous_tactile:
        extra['ignored_previous_tactile_contacts'] = world.ignored_previous_touches
    if shadow_previous_tactile:
        extra['previous_tactile_shadow'] = world.previous_tactile_shadow
    return dict(seed=episode.seed, duration_s=episode.duration_s, physical_balls=count,
                forecast_tracks=len(rows), admitted_tracks=len(world.had_candidates),
                assigned_tracks=len(evaluation.assignment_evidence),
                retrospectively_identified_assigned_launches=evaluation.assigned_sources(launch_indices),
                max_concurrent_assignments=world.max_concurrent, held=sum(row['held'] for row in rows),
                qualified=sum(row['qualified'] for row in rows), identity_confirmed_qualified=credited,
                identity_confirmed_qualified_per_minute=60. * credited / episode.duration_s,
                arm_collision_steps=world.collision_steps, collision_rejections=world.collision_rejections,
                declined_tactile_bindings=world.rejected_touches, identity_audit=bindings, tracks=rows, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=15101)
    parser.add_argument('--blocks', type=int, choices=range(1, 7), default=1)
    parser.add_argument('--output', type=Path, default=ROOT / 'anonymous_two_cart_burst.json')
    args = parser.parse_args()
    result = run_closed_loop(make_episode(args.seed, (0., 0., -9.81), .002, blocks=args.blocks))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: result[key] for key in (
        'physical_balls', 'forecast_tracks', 'admitted_tracks', 'held', 'qualified',
        'identity_confirmed_qualified')}, indent=2))


if __name__ == '__main__':
    main()
