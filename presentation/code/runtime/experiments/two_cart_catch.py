"""Independent mobile arms, one per cart, with online intercept assignment."""

import argparse
from collections import Counter
from functools import partial
import json

import numpy as np

from experiments.dual_burst import ArmController, SharedWorld, run_episode
from experiments.dual_burst_dispatch import SharedCart
from experiments.two_cart_arrival_margin import ArrivalMarginDispatcher, MIN_IDLE_OFFER
from experiments.two_cart_dispatch import FlightDispatcher, path_clearance
from experiments.two_cart_launches import DEMO_SEED, make_episode
from experiments.two_cart_reassign import ReassignDispatcher
from experiments.wide_observed_catch import READY_POSTURE
from scene_setup.mobile_scene import BASE_JOINTS, build_mobile_scene
from scene_setup.two_cart_scene import (CART_CLEARANCE_M, CartArmProjection, build_two_cart_scene,
                                        cart_name, home_two_cart_data)


class TwoCartWorld(SharedWorld):
    def __init__(self, arm_count, ball_count, *, policy, dispatcher=None, arm_class=ArmController,
                 cart_class=SharedCart):
        self.model = build_two_cart_scene(arm_count, ball_count)
        self.data = home_two_cart_data(self.model, READY_POSTURE)
        if dispatcher is not None:
            self.dispatcher = dispatcher
        elif policy == 'margin':
            self.dispatcher = ArrivalMarginDispatcher()
        else:
            self.dispatcher = ReassignDispatcher() if policy == 'reassign' else FlightDispatcher(policy)
        self.carts = tuple(cart_class(self.model, self.data,
                                      joint_names=tuple(cart_name(i, name) for name in BASE_JOINTS),
                                      body_name=cart_name(i, 'link_base')) for i in range(arm_count))
        proxy = build_mobile_scene()
        self.arms = [arm_class(self, i, proxy, view=CartArmProjection(self.model, i, proxy), cart=cart)
                     for i, cart in enumerate(self.carts)]
        self.setup_contacts(ball_count)
        self.cart_geoms = {geom: i for i, arm in enumerate(self.arms) for geom in arm.view.world_base_geom_ids}
        self.cart_collision_steps = 0
        self.route_corrections_blocked = 0
        self.last_cart_xy = np.array([self.data.qpos[cart.qadr] for cart in self.carts])
        self.initial_cart_xy = self.last_cart_xy.copy()
        self.travel_m = np.zeros(arm_count)
        self.min_spacing = float(np.linalg.norm(self.last_cart_xy[0] - self.last_cart_xy[1])) if arm_count == 2 else None
        self.cart_dispatch = [Counter(camera_ticks=0, idle_ticks=0, idle_feasible_ticks=0,
                                     idle_feasible_unassigned_ticks=0, idle_distinct_feasible_unassigned_ticks=0,
                                     idle_no_feasible_ticks=0, idle_no_delivered_track_ticks=0,
                                     assigned_ticks=0) for _ in self.arms]
        self.cart_decision_log = []
        self.last_cart_decisions = [None] * arm_count

    def schedule(self, now, candidates, flights):
        idle_before = {arm.index for arm in self.arms if arm.task is None}
        self.dispatcher.last_options = {}
        if isinstance(self.dispatcher, ReassignDispatcher):
            transition = self.dispatcher.reconsider(self.data, now, candidates, self.arms, flights)
            if transition is not None:
                self.apply_reallocation(now, candidates, flights, transition)
                self.record_dispatch(now, candidates, flights, idle_before)
                return
        selected = self.dispatcher.select(self.data, now, candidates, self.arms, flights)
        for job in selected:
            self.assign_job(now, job, flights[job.offer.slot])
        self.dispatcher.decide_remaining(self.data, now, candidates, self.arms, flights)
        self.refine_routes(now)
        self.record_dispatch(now, candidates, flights, idle_before)

    def record_dispatch(self, now, candidates, flights, idle_before):
        paths = [cart.path for cart in self.carts]
        for arm in self.arms:
            stats = self.cart_dispatch[arm.index]
            stats['camera_ticks'] += 1
            event = dict(time_s=now, arm=arm.index)
            if arm.task is not None:
                stats['assigned_ticks'] += 1
                row = arm.task.row
                state, reason = 'assigned', 'task_active'
                if arm.release_at is not None and now >= arm.release_at - 1.e-9:
                    state, reason = 'releasing', 'release_in_progress'
                elif (row['contact_s'] is not None and now >= row['contact_s'] + .30
                      and arm.continuous_hold and arm.touched & arm.view.world_finger_geoms):
                    state, reason = 'holding', 'physical_hold'
                event.update(ball_id=row['id'], arrival_margin_s=row.get('arrival_margin_s'))
                if arm.index in idle_before:
                    stats['idle_ticks'] += 1
                    stats['idle_feasible_ticks'] += 1
            else:
                stats['idle_ticks'] += 1
                state, reason = 'idle', 'no_delivered_track'
                if not candidates:
                    stats['idle_no_delivered_track_ticks'] += 1
                else:
                    by_ball = self.dispatcher.last_options.get(arm.index, {})
                    # A single-car route must still clear the other car's current
                    # reservation. Report provisional offers separately.
                    safe = []
                    has_eligible = False
                    lacks_margin = False
                    for jobs in by_ball.values():
                        for job in jobs:
                            qualifies = (self.dispatcher.idle_offer_ok(self.data, now, arm, job, flights)
                                         if isinstance(self.dispatcher, ReassignDispatcher) else job.value > .32)
                            if not qualifies:
                                lacks_margin |= (isinstance(self.dispatcher, ArrivalMarginDispatcher)
                                                 and job.value >= MIN_IDLE_OFFER)
                                continue
                            has_eligible = True
                            trial = paths.copy()
                            trial[arm.index] = job.path
                            if path_clearance(trial, now) >= CART_CLEARANCE_M + .025:
                                safe.append(job.offer.slot)
                    if safe:
                        stats['idle_feasible_ticks'] += 1
                        stats['idle_feasible_unassigned_ticks'] += 1
                        distinct = any(not flights[slot].assigned and not flights[slot].abandoned for slot in safe)
                        stats['idle_distinct_feasible_unassigned_ticks'] += int(distinct)
                        state = 'deferred'
                        reason = 'waiting_for_observation' if distinct else 'other_cart_selected'
                    else:
                        stats['idle_no_feasible_ticks'] += 1
                        reason = ('route_conflict' if has_eligible else 'arrival_margin_low' if lacks_margin
                                  else 'low_task_score' if by_ball
                                  else 'no_reachable_ball')
            event.update(state=state, reason=reason)
            signature = state, reason, event.get('ball_id')
            if self.last_cart_decisions[arm.index] != signature:
                self.cart_decision_log.append(event)
                self.last_cart_decisions[arm.index] = signature

    def assign_job(self, now, job, flight, *, transfer=None):
        offer = job.offer
        arm = self.arms[offer.arm]
        if isinstance(self.dispatcher, ArrivalMarginDispatcher):
            flight.row['arrival_margin_s'] = self.dispatcher.reserve(self.data, now, arm, job, flight)
        if arm.cart.path is not job.path:
            arm.cart.path = job.path
            arm.cart.refined = False
        arm.assign(flight, offer, now)
        flight.row.setdefault('first_assignment_s', now)
        flight.row.update(dispatch_value=job.value, dispatch_distance_m=job.distance,
                          cart_travel_m=sum(attempt['cart_travel_m'] for attempt in flight.row.get('attempts', ())),
                          predicted_intercept_s=offer.hit,
                          cart_request_s=job.path.curve.x[0] if job.path.curve is not None
                          and job.path.curve.x[0] >= now - 1.e-9 else None)
        if transfer is None:
            self.dispatcher.log(flight, now, 'assigned', self.dispatcher.policy, arm.index)
        else:
            self.dispatcher.log(flight, now, 'reassigned', 'new_observed_conflict', arm.index,
                                to_arm=arm.index, **transfer)

    def apply_reallocation(self, now, candidates, flights, change):
        old_arm = self.arms[change.old_arm]
        if old_arm.task.spec.index != change.old_slot:
            raise ValueError('A reallocation must apply to the reservation that was evaluated')
        trigger = flights[change.trigger.offer.slot]
        previous = old_arm.relinquish(now)
        old_arm.last_switch_s = now
        event = dict(from_arm=old_arm.index, trigger_ball_id=trigger.spec.index,
                     trigger_forecast_s=trigger.row['forecast_s'], trigger_feasible_carts=list(change.trigger_carts),
                     estimated_gain=change.gain)
        if change.arrival_margins_s is not None:
            event['arrival_margins_s'] = change.arrival_margins_s
            self.dispatcher.margin_decisions.append(dict(time_s=now, old_ball_id=change.old_slot,
                                                          trigger_ball_id=trigger.spec.index, state='accepted',
                                                          reason='arrival_margin_met',
                                                          arrival_margins_s=change.arrival_margins_s))
        companion = change.companion
        if companion is not None and companion.offer.slot == change.old_slot:
            self.assign_job(now, companion, previous, transfer=event)
        else:
            self.dispatcher.abandon(previous, now, 'new_observed_conflict', **event)
            previous.row['end_s'] = now
            if companion is not None:
                self.assign_job(now, companion, flights[companion.offer.slot])
        self.assign_job(now, change.trigger, trigger)
        self.dispatcher.decide_remaining(self.data, now, candidates, self.arms, flights)

    def refine_routes(self, now):
        for arm in self.arms:
            path = arm.cart.path
            arm.cart.refine(now, [arm])
            if (arm.cart.path is not path and len(self.carts) == 2
                    and path_clearance([cart.path for cart in self.carts], now) < CART_CLEARANCE_M + .015):
                arm.cart.path = path
                arm.base.goal = path.goal.copy()
                arm.task.row['cart_goal'] = path.goal.tolist()
                self.route_corrections_blocked += 1

    def read_contacts(self):
        arm_collision = super().read_contacts()
        cart_collision = False
        for contact in self.data.contact:
            a, b = self.cart_geoms.get(contact.geom1), self.cart_geoms.get(contact.geom2)
            if a is not None and b is not None and a != b and contact.dist < -.0003:
                cart_collision = True
        self.cart_collision_steps += int(cart_collision)
        positions = np.array([self.data.qpos[cart.qadr] for cart in self.carts])
        distance = np.linalg.norm(positions - self.last_cart_xy, axis=1)
        self.travel_m += distance
        self.last_cart_xy = positions
        if self.min_spacing is not None:
            self.min_spacing = min(self.min_spacing, float(np.linalg.norm(positions[0] - positions[1])))
        for arm in self.arms:
            if arm.task is not None:
                arm.task.row['cart_travel_m'] += float(distance[arm.index])
        return arm_collision or cart_collision

    def flight_grounded(self, flight, now):
        if flight.track.estimate is not None:
            self.dispatcher.abandon(flight, now, 'window_closed')

    def finish_episode(self, now, flights):
        for flight in flights:
            if flight.track.estimate is not None:
                self.dispatcher.abandon(flight, now, 'window_closed')
        rejected = Counter(flight.row['abandoned_reason'] for flight in flights if flight.abandoned)
        changes = Counter(event['state'] for flight in flights for event in flight.row.get('decision_log', ())
                          if 'from_arm' in event)
        return dict(cart_count=len(self.carts), policy=self.dispatcher.policy, cart_collision_steps=self.cart_collision_steps,
                    cart_paths_m=self.travel_m.tolist(), initial_cart_xy=self.initial_cart_xy.tolist(),
                    final_cart_xy=self.last_cart_xy.tolist(), min_cart_spacing_m=self.min_spacing,
                    route_corrections_blocked=self.route_corrections_blocked, abandonment=dict(rejected),
                    cart_dispatch=[dict(arm=i, **stats) for i, stats in enumerate(self.cart_dispatch)],
                    cart_decision_log=self.cart_decision_log,
                    margin_decisions=getattr(self.dispatcher, 'margin_decisions', []),
                    reassignments=changes['reassigned'], precontact_drops=changes['abandoned'])


def run_two_cart(episode, arm_count, *, policy='window', save=None):
    return run_episode(episode, arm_count, save=save, make_world=partial(TwoCartWorld, policy=policy))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--arms', type=int, choices=(1, 2), default=2)
    parser.add_argument('--policy', choices=('greedy', 'window', 'reassign', 'margin'), default='window')
    parser.add_argument('--blocks', type=int, default=6)
    parser.add_argument('--conflicts', action='store_true', help='use the targeted conflict launch cohort')
    parser.add_argument('--save')
    args = parser.parse_args()
    if args.conflicts or args.policy in ('reassign', 'margin'):
        from experiments.two_cart_conflict_launches import DEMO_SEED as seed, make_episode as launcher
    else:
        seed, launcher = DEMO_SEED, make_episode
    episode = launcher(seed if args.seed is None else args.seed, (0., 0., -9.81), .002, blocks=args.blocks)
    result = run_two_cart(episode, args.arms, policy=args.policy, save=args.save)
    print(json.dumps({key: value for key, value in result.items() if key != 'shots'}), flush=True)
    for row in result['shots']:
        print(row['id'], row['group'], row['arm'], row.get('abandoned_reason'), row['reason'],
              row['contact_s'], row['peak_accel'], flush=True)


if __name__ == '__main__':
    main()
