"""Run independent arm MPCs in one physical world with observed burst arrivals."""

import argparse
from dataclasses import dataclass, replace
import json
from types import SimpleNamespace

import mujoco
import numpy as np

from controllers.ball_observer import crossing_durations
from controllers.catch_approach import CatchApproach
from controllers.catching_mpc import AccelerationReference, braking_reference
from controllers.deadline_arm_filter import DeadlineArmFilter
from controllers.follow_through import FollowThrough, StopReference
from controllers.hand import LeapHand
from controllers.lock_timing import RULES
from controllers.release_reset import ReleaseReset
from experiments.active_ball_catch import hold_plan
from experiments.dual_burst_dispatch import SharedCart, dispatch
from experiments.dual_burst_launches import BurstLaunch, DEMO_SEED, make_episode
from experiments.fast_retention_catch import FastPreshape
from experiments.integrated_observed_catch import OFFSETS
from experiments.learned_velocity_match import ROOT
from experiments.mixed_mobile_observed_catch import MixedBase, MixedCatchMPC
from experiments.rolling_success import StudyTrack
from experiments.wide_observed_catch import READY_POSTURE, lower_palm_for_release
from scene_setup.dual_mobile_scene import (ArmProjection, arm_capture_center, ball_geom_name, ball_joint_name,
                                          build_arm_proxy, build_dual_mobile_scene, home_dual_data, launch_ball)


CAMERA_PERIOD = .020
HOLD_DWELL = .772
OPEN_DURATION = .28
RELEASE_RECOVERY_WINDOW = 1.34


@dataclass
class Flight:
    spec: BurstLaunch
    track: StudyTrack
    row: dict
    live: bool = False
    assigned: bool = False
    blocked: bool = False
    dropped: bool = False
    predicted: np.ndarray | None = None
    abandoned: bool = False


class SharedWorld:
    def __init__(self, arm_count, ball_count):
        self.model = build_dual_mobile_scene(arm_count, ball_count)
        self.data = home_dual_data(self.model, READY_POSTURE)
        proxy = build_arm_proxy(self.model)
        self.cart = SharedCart(self.model, self.data)
        self.carts = (self.cart,)
        self.arms = [ArmController(self, i, proxy) for i in range(arm_count)]
        self.setup_contacts(ball_count)

    def setup_contacts(self, ball_count):
        self.geom_arm = {geom: arm.index for arm in self.arms for geom in arm.view.world_geom_ids}
        self.ball_geom = [self.model.geom(ball_geom_name(i)).id for i in range(ball_count)]
        self.floor = self.model.geom('floor').id
        self.ball_xyz = np.array([[self.model.joint(ball_joint_name(i)).qposadr[0] + k for k in range(3)]
                                  for i in range(ball_count)])
        self.probe = mujoco.MjData(self.model) if len(self.arms) > 1 else None
        self.collision_steps = 0
        self.collision_rejections = 0
        self.contacts = [set() for _ in self.ball_geom]
        self.geom_ball = {geom: i for i, geom in enumerate(self.ball_geom)}

    def schedule(self, now, candidates, flights):
        for offer in dispatch(self.cart, self.data, now, candidates, self.arms):
            self.arms[offer.arm].assign(flights[offer.slot], offer, now)
        self.cart.refine(now, self.arms)

    def finish_episode(self, now, flights):
        return {}

    def flight_grounded(self, flight, now):
        pass

    def read_contacts(self):
        self.contacts = [set() for _ in self.ball_geom]
        collision = False
        for contact in self.data.contact:
            a, b = contact.geom1, contact.geom2
            if a in self.geom_ball:
                self.contacts[self.geom_ball[a]].add(b)
            if b in self.geom_ball:
                self.contacts[self.geom_ball[b]].add(a)
            collision |= self.arms_touch(contact)
        self.collision_steps += int(collision)
        return collision

    def arms_touch(self, contact):
        a, b = self.geom_arm.get(contact.geom1), self.geom_arm.get(contact.geom2)
        return contact.dist < -.0003 and a is not None and b is not None and a != b

    def safe_reference(self, arm, plan, now):
        if self.probe is None:
            return True
        self.probe.qpos[:] = self.data.qpos
        self.probe.qpos[self.ball_xyz] = self.model.qpos0[self.ball_xyz]
        for stamp in np.linspace(plan.observation_time, min(plan.intercept_time, now + .46), 7):
            for other in self.arms:
                proposed = plan if other is arm else other.reference_at(stamp)
                self.probe.qpos[other.view.world_arm_qadr] = proposed.reference(stamp)[0]
                self.probe.qpos[other.cart.qadr] = other.cart.path.reference(stamp)[0]
            mujoco.mj_fwdPosition(self.model, self.probe)
            if any(self.arms_touch(contact) for contact in self.probe.contact):
                self.collision_rejections += 1
                return False
        return True


class ArmController:
    """Run the existing seven-axis MPC, hand controller and release policy per arm."""

    def __init__(self, world, index, proxy, *, view=None, cart=None):
        self.world, self.index = world, index
        self.view = ArmProjection(world.model, index, proxy) if view is None else view
        self.cart = world.cart if cart is None else cart
        self.model = self.view.model
        data = self.view.sync(world.data)
        self.hand = LeapHand(self.model)
        self.stop = FollowThrough()
        self.base = MixedBase(self.model, self.capture())
        self.rotation = data.body('hand/palm_lower').xmat.reshape(3, 3).copy()
        self.reset = ReleaseReset(self.model, READY_POSTURE)
        self.tracker = DeadlineArmFilter(self.model, SimpleNamespace(estimate=None), True, fast=True, refine=True)
        self.tracker.config = replace(self.tracker.config, speed=.985)
        self.tracker.touched = True
        self.reference = hold_plan(self.model, data)
        self.pending = self.task = None
        self.qvel_before = np.zeros(7)
        self.force_limit = np.max(np.abs(world.model.actuator_forcerange[self.view.world_arm_actuators]), axis=1)

    def capture(self):
        return arm_capture_center(self.world.data, self.index)

    def reference_at(self, stamp):
        return self.pending if self.pending is not None and self.pending.observation_time <= stamp else self.reference

    def assign(self, flight, offer, now):
        data = self.view.sync(self.world.data)
        self.task = flight
        flight.assigned = True
        flight.predicted = offer.point.copy()
        flight.row.update(arm=self.index, assignment_s=now, mode=offer.mode,
                          cart_goal=self.cart.path.goal.tolist())
        self.base.begin(data)
        self.base.mode = offer.mode
        self.base.goal = self.cart.path.goal + self.view.offset_xy
        self.base.intercept_height = float(offer.point[2])
        if offer.mode == 'front':
            self.base.short_plane = np.array([-1., 0., 0.]), -float(self.capture()[0])
        self.base.observed_horizontal_speed = float(np.linalg.norm(flight.track.estimate.velocity[:2]))
        self.mpc = MixedCatchMPC(self.model, data, .2, base=self.base, capture_rotation=self.rotation,
                                 observer=flight.track, rule=RULES['rolling'], planning_speed_limit=.97,
                                 acceleration_limit=3., follow_through=self.stop, approach=CatchApproach(fraction=.14))
        self.closure = FastPreshape(self.model, self.hand, base=self.base)
        self.tracker.observer = flight.track
        self.tracker.touched = False
        self.deadlines_start = self.tracker.deadline_misses
        self.qp_start = flight.row['qp_overruns']
        self.reset.begin()
        self.pending = None
        self.nominal, self.expires = offer.hit, offer.hit + .24
        self.braking = self.tip_checked = False
        self.close = self.release_at = self.release_pose = self.detached_since = None
        self.relative_origin = None
        self.hold_steps = 0
        self.continuous_hold = True
        self.touched = set()
        flight.row.update(peak_accel=0., peak_speed=0., force_fraction=0., joint_margin_rad=float('inf'))
        for prior in flight.row.get('attempts', ()):
            for key in ('peak_speed', 'force_fraction'):
                flight.row[key] = max(flight.row[key], prior[key])
            flight.row['joint_margin_rad'] = min(flight.row['joint_margin_rad'], prior['joint_margin_rad'])
            if prior['peak_accel'] > flight.row['peak_accel']:
                flight.row.update(peak_accel=prior['peak_accel'], peak_accel_s=prior.get('peak_accel_s'),
                                  peak_accel_joint=prior.get('peak_accel_joint'))
            flight.row['arm_collision'] |= prior['arm_collision']

    def relinquish(self, now):
        """Archive an uncontacted approach and brake from the physical arm state."""
        flight = self.task
        row = flight.row
        if row['contact_s'] is not None or self.release_at is not None:
            raise ValueError('A contacted or releasing ball cannot be reassigned')
        data = self.view.sync(self.world.data)
        self.reference = self.stop_arm(data, now)
        keys = ('arm', 'assignment_s', 'plan_s', 'peak_speed', 'peak_accel', 'peak_accel_s', 'peak_accel_joint',
                'joint_margin_rad', 'force_fraction', 'arm_collision', 'cart_travel_m')
        attempt = {key: row[key] for key in keys if key in row}
        attempt.update(end_s=now, arm_deadline_misses=self.tracker.deadline_misses - self.deadlines_start,
                       qp_overruns=row['qp_overruns'] - self.qp_start)
        row.setdefault('attempts', []).append(attempt)
        row.update(arm=None, assignment_s=None, plan_s=None, arm_deadline_misses=attempt['arm_deadline_misses'])
        for key in ('cart_request_s', 'cart_goal', 'predicted_intercept_s', 'dispatch_value', 'dispatch_distance_m', 'mode'):
            row.pop(key, None)
        flight.assigned = False
        flight.predicted = None
        self.task = self.pending = None
        self.tracker.touched = True
        return flight

    def stop_arm(self, data, now):
        checker = self.mpc.checker
        q, v = data.qpos[checker.qadr], data.qvel[checker.dofs]
        if self.stop.fits(q, v, checker.lower, checker.upper):
            return self.stop.reference_from_state(now, q, v)
        return braking_reference(self.model, data, now)

    def plan(self, data, now):
        estimate = self.task.track.estimate
        if self.base.mode == 'front':
            stamps = self.base.short_crossings(estimate)
            if stamps:
                self.nominal = stamps[len(stamps) // 2]
            durations = [stamp - now - self.mpc.period for stamp in stamps
                         if .085 <= stamp - now - self.mpc.period <= .55]
        else:
            stamp = estimate.descending_crossing(self.base.intercept_height)
            if stamp is not None:
                self.nominal = stamp
            durations = crossing_durations(estimate, self.base.intercept_height, OFFSETS, now, self.mpc.period)
        if not durations or now >= self.expires:
            return
        plan, info = self.mpc.solve(data, *estimate.at(now), now, self.reference, durations=durations)
        missed = info['wall_s'] > self.mpc.period
        self.task.row['qp_overruns'] += int(missed)
        if not missed and plan is not None and self.world.safe_reference(self, plan, now):
            self.pending = plan
            self.task.predicted = getattr(plan, 'forecast_point', plan.point).copy()

    def release(self, data, now, touching):
        if self.release_pose is None:
            self.release_pose = data.ctrl[self.hand.ids].copy()
            self.reference = self.stop_arm(data, now)
            self.pending = None
        elapsed = now - self.release_at
        if not self.tip_checked and elapsed >= .16 - 1.e-9:
            self.tip_checked = True
            if touching:
                self.reference = lower_palm_for_release(self.model, data, now)
        self.hand.command(data, self.release_pose, self.hand.open_pose, elapsed / OPEN_DURATION)
        if self.base.retention_preshape_angle is not None:
            recovery = self.reset.update(data, self.mpc.checker, now, self.release_at,
                                         self.release_at + RELEASE_RECOVERY_WINDOW, touching)
            if recovery is not None:
                self.reference = recovery

    def physical_ball_slot(self):
        """Select the sampled projectile for this arm's tactile/physical measurements."""
        return self.task.spec.index if self.task is not None else None

    def command(self, now, planning_tick):
        contact = self.task is not None and self.task.row['contact_s'] is not None
        slot = self.physical_ball_slot() if contact else None
        data = self.view.sync(self.world.data, ball_index=slot)
        self.qvel_before = self.world.data.qvel[self.view.world_arm_dofs].copy()
        # Same inverse-dynamics feedforward for each arm and the two arm counts.
        self.tracker.base_acceleration = (self.base.dofs, self.cart.path.reference(now)[2])
        if self.task is not None:
            row = self.task.row
            if self.release_at is None and (self.task.dropped or now >= self.expires):
                self.release_at = now
                row['release_s'] = now
            if self.release_at is not None and now >= self.release_at - 1.e-9:
                self.release(data, now, bool(self.touched & self.view.world_hand_geoms))
            elif contact:
                if not self.braking:
                    self.reference = self.stop_arm(data, now)
                    self.pending = None
                    self.braking = True
                    if row['plan_s'] is not None:
                        self.close = now
                if self.close is not None:
                    self.closure.command(self.model, data, now - self.close)
            else:
                if self.pending is not None and self.pending.observation_time <= now + 1.e-9:
                    self.reference, self.pending = self.pending, None
                    self.mpc.on_applied(self.reference, now)
                    if row['plan_s'] is None:
                        row['plan_s'] = now
                if isinstance(self.reference, AccelerationReference) and now >= self.reference.intercept_time - 1.e-9:
                    self.reference = self.stop_arm(data, now)
                if planning_tick:
                    self.plan(data, now)
                start = row['assignment_s']
                self.closure.prepare(self.model, data, now - start, self.nominal - start)
        self.tracker.command(data, self.reference, now)
        self.view.apply(self.world.data)

    def measure(self, now, collision):
        if self.task is None:
            return
        world, row = self.world, self.task.row
        slot = self.physical_ball_slot()
        self.touched = world.contacts[slot] if slot is not None else set()
        hand_contact = bool(self.touched & self.view.world_hand_geoms)
        if row['contact_s'] is not None and any(i != slot and contacts & self.view.world_hand_geoms
                                                for i, contacts in enumerate(world.contacts)):
            row['cross_ball_contact_steps'] += 1
        releasing = self.release_at is not None and now >= self.release_at - 1.e-9
        dt = world.model.opt.timestep
        if hand_contact and row['contact_s'] is None and not releasing:
            row['contact_s'] = now
            projectile = world.data.joint(ball_joint_name(slot))
            row['contact_ball'] = projectile.qpos[:3].tolist()
            row['contact_palm'] = self.capture().tolist()
            row['contact_ball_velocity'] = projectile.qvel[:3].tolist()
            self.release_at = now + HOLD_DWELL
            row['release_s'] = self.release_at
            self.tracker.touched = True
            self.task.blocked = True
        if row['contact_s'] is not None and not releasing:
            v_previous = self.view.data.qvel.copy()
            data = self.view.sync(world.data, ball_index=slot)
            self.closure.observe(self.model, data, velocity=v_previous)
            if now + dt >= row['contact_s'] + .30 - 1.e-9:
                palm = world.data.body(self.view.world_palm_id)
                relative = palm.xmat.reshape(3, 3).T @ (world.data.joint(ball_joint_name(slot)).qpos[:3] - palm.xpos)
                if self.relative_origin is None:
                    self.relative_origin = relative.copy()
                row['drift_m'] = max(row['drift_m'], float(np.linalg.norm(relative - self.relative_origin)))
                self.hold_steps += 1
                self.continuous_hold &= bool(self.touched & self.view.world_finger_geoms) and world.floor not in self.touched
        v = world.data.qvel[self.view.world_arm_dofs]
        q = world.data.qpos[self.view.world_arm_qadr]
        checker = self.mpc.checker
        row['peak_speed'] = max(row['peak_speed'], float(np.max(np.abs(v))))
        acceleration = np.abs(v - self.qvel_before) / dt
        if np.max(acceleration) > row['peak_accel']:
            row.update(peak_accel=float(np.max(acceleration)), peak_accel_s=now,
                       peak_accel_joint=int(np.argmax(acceleration)) + 1)
        row['force_fraction'] = max(row['force_fraction'], float(np.max(
            np.abs(world.data.actuator_force[self.view.world_arm_actuators]) / self.force_limit)))
        row['joint_margin_rad'] = min(row['joint_margin_rad'], float(min(np.min(q - checker.lower), np.min(checker.upper - q))))
        row['arm_collision'] |= collision
        if releasing:
            if self.reset.plan is not None:
                self.reset.sample(self.view.sync(world.data, ball_index=slot, forward=False))
            self.detached_since = None if hand_contact else now if self.detached_since is None else self.detached_since
            curve_end = (self.reference.start + self.reference.duration
                         if isinstance(self.reference, StopReference) else self.release_at + OPEN_DURATION)
            early_end = (self.detached_since is not None and now >= self.detached_since + .04
                         and now >= max(curve_end + .04, self.release_at + OPEN_DURATION)
                         and (self.base.retention_preshape_angle is None or self.reset.plan is not None
                              or now >= self.release_at + .46)
                         and np.max(np.abs(v)) < .05)
            if early_end or now >= self.release_at + RELEASE_RECOVERY_WINDOW:
                self.finish(now)

    def finish(self, now):
        row = self.task.row
        held = (row['contact_s'] is not None and row['plan_s'] is not None and self.continuous_hold
                and self.hold_steps >= round(.45 / self.world.model.opt.timestep) and row['drift_m'] <= .025)
        qualified = (held and row['peak_speed'] <= 1. and row['peak_accel'] <= 4. and row['joint_margin_rad'] >= 0.
                     and row['force_fraction'] <= 1.000001 and not row['arm_collision'])
        row.update(held=int(held), qualified=int(qualified), end_s=now,
                   arm_deadline_misses=self.tracker.deadline_misses - self.deadlines_start
                   + sum(prior['arm_deadline_misses'] for prior in row.get('attempts', ())),
                   reason='qualified' if qualified else 'limits' if held else 'hold_lost' if row['contact_s'] is not None
                   else 'no_contact' if row['plan_s'] is not None else 'no_plan')
        row.update(self.reset.readings)
        self.task = self.pending = None
        self.tracker.touched = True
        self.reference = hold_plan(self.model, self.view.sync(self.world.data))


def run_episode(episode, arm_count, *, save=None, make_world=SharedWorld):
    ball_count = len(episode.launches)
    world = make_world(arm_count, ball_count)
    dt = world.model.opt.timestep
    camera_steps = round(CAMERA_PERIOD / dt)
    starts, flights = {}, []
    for launch in episode.launches:
        track = StudyTrack(world.model.opt.gravity, np.random.SeedSequence([episode.seed, launch.index, 93]),
                           seed=episode.seed, case=launch.index, profile='normal', long_track=True)
        track.min_frames, track.noise_m = 4, .001
        row = dict(id=launch.index, slot=launch.index, launch_s=launch.launch_s, group=launch.group,
                   heading_deg=launch.heading_deg, kind=launch.kind, target=launch.target, first_observation_s=None,
                   last_observation_s=None,
                   forecast_s=None, first_prediction_frames=0, assignment_s=None, arm=None, plan_s=None,
                   contact_s=None, release_s=None, end_s=None, qualified=0, held=0, peak_accel=None,
                   arm_collision=False, qp_overruns=0, drift_m=0., busy_at_forecast=False,
                   cross_ball_contact_steps=0)
        flights.append(Flight(launch, track, row))
        starts.setdefault(round(launch.launch_s / dt), []).append(launch.index)
    frames = []
    max_concurrent, max_observed, cart_excursion = 0, 0, 0.
    steps = round(episode.duration_s / dt)
    for step in range(steps + 1):
        now = float(world.data.time)
        for slot in starts.get(step, ()):
            flight = flights[slot]
            launch_ball(world.model, world.data, slot, flight.spec.position, flight.spec.velocity)
            world.contacts[slot].clear()
            flight.live = True
        if step % camera_steps == 0:
            candidates = {}
            for slot, flight in enumerate(flights):
                if not flight.live or flight.blocked or flight.dropped or flight.abandoned:
                    continue
                estimate = flight.track.sample(now, world.data.joint(ball_joint_name(slot)).qpos[:3])
                if estimate is None:
                    continue
                if flight.row['forecast_s'] is None:
                    flight.row.update(first_observation_s=flight.track.frames[0][0],
                                      last_observation_s=flight.track.frames[-1][0], forecast_s=estimate.time,
                                      first_prediction_frames=len(flight.track.frames),
                                      busy_at_forecast=all(arm.task is not None for arm in world.arms))
                if not flight.assigned:
                    candidates[slot] = flight.track
            max_observed = max(max_observed, len(candidates))
            world.schedule(now, candidates, flights)
            max_concurrent = max(max_concurrent, sum(arm.task is not None for arm in world.arms))
        if save is not None:
            frames.append((now, world.data.qpos.copy(), [flight.live for flight in flights],
                           [flight.row['arm'] if flight.assigned else -1 for flight in flights],
                           [flight.predicted.copy() if flight.predicted is not None and not flight.blocked
                            and not flight.dropped else np.full(3, np.nan) for flight in flights],
                           [0 if flight.row['forecast_s'] is None else 3 if flight.abandoned
                            else 4 if flight.assigned and flight.row['end_s'] is not None else 2 if flight.assigned
                            else 1 for flight in flights]))
        if step == steps:
            break
        for cart in world.carts:
            cart.command(world.data, now)
        # Stagger the two independent 20 ms MPC calls by 10 ms.
        for arm in world.arms:
            arm.command(now, (step - arm.index * (camera_steps // 2)) % camera_steps == 0)
        mujoco.mj_step(world.model, world.data)
        mujoco.mj_kinematics(world.model, world.data)
        collision = world.read_contacts()
        for slot, flight in enumerate(flights):
            if flight.live and world.floor in world.contacts[slot] and not flight.blocked:
                if not flight.dropped:
                    world.flight_grounded(flight, now + dt)
                flight.dropped = True
                if not flight.assigned and flight.row['end_s'] is None:
                    flight.row['end_s'] = now + dt
        for arm in world.arms:
            arm.measure(now, collision)
        cart_excursion = max(cart_excursion, *(float(np.linalg.norm(world.data.qpos[cart.qadr])) for cart in world.carts))
    for arm in world.arms:
        if arm.task is not None:
            arm.finish(float(world.data.time))
    extra = world.finish_episode(float(world.data.time), flights)
    for flight in flights:
        if not flight.assigned:
            flight.row['reason'] = 'abandoned' if flight.abandoned else 'unassigned'
            if flight.row['end_s'] is None:
                flight.row['end_s'] = float(world.data.time)
        times = [flight.row[key] for key in ('first_observation_s', 'forecast_s', 'assignment_s', 'plan_s')
                 if flight.row[key] is not None]
        if times and (times[0] < flight.spec.launch_s - 1.e-8 or np.any(np.diff(times) < -1.e-8)):
            raise ValueError('A command used a flight track before its delivery')
        if flight.row['forecast_s'] is not None and (flight.row['first_prediction_frames'] != 4 or
                flight.row['last_observation_s'] + flight.track.latency_s > flight.row['forecast_s'] + 1.e-8):
            raise ValueError('A forecast used a camera frame before delivery')
    rows = [flight.row for flight in flights]
    qualified = sum(row['qualified'] for row in rows)
    result = dict(seed=episode.seed, duration_s=episode.duration_s, arm_count=arm_count, ball_count=ball_count,
                  fresh_physical_continuation=True, held=sum(row['held'] for row in rows), qualified=qualified,
                  qualified_per_minute=60 * qualified / episode.duration_s, max_concurrent=max_concurrent,
                  max_observed_unassigned=max_observed, max_cart_excursion_m=cart_excursion,
                  arm_collisions=world.collision_steps, collision_rejections=world.collision_rejections, shots=rows,
                  **extra)
    if save is not None:
        time, qpos, active, assigned, predicted, decision = (np.asarray(values) for values in zip(*frames))
        np.savez_compressed(ROOT / f'{save}_trace.npz', time=time, qpos=qpos, active=active,
                            assigned=assigned, predicted=predicted, decision=decision)
        (ROOT / f'{save}_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=DEMO_SEED)
    parser.add_argument('--arms', type=int, choices=(1, 2), default=2)
    parser.add_argument('--blocks', type=int, default=6)
    parser.add_argument('--straight', action='store_true')
    parser.add_argument('--save')
    args = parser.parse_args()
    gravity = (0., 0., -9.81)
    episode = make_episode(args.seed, gravity, .002, blocks=args.blocks, straight=args.straight)
    result = run_episode(episode, args.arms, save=args.save)
    print(json.dumps({key: value for key, value in result.items() if key != 'shots'}), flush=True)
    for row in result['shots']:
        print(row['id'], row['group'], row['kind'], row['arm'], row['mode'] if row['arm'] is not None else '-',
              row['plan_s'], row['contact_s'], row['reason'], row['peak_accel'], flush=True)


if __name__ == '__main__':
    main()
