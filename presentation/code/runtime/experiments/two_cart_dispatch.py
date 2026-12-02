"""Observed time-window matching and abandonment for independent mobile robots."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from experiments.dual_burst_dispatch import CartPath, Offer, arc_offers, arm_offer, local_palm_xy
from experiments.integrated_observed_catch import BANDS
from experiments.mobile_observed_catch import ObservedBase
from scene_setup.two_cart_scene import CART_CLEARANCE_M


OPTIMISTIC_INTERCEPT_LEAD_S = .12


@dataclass(frozen=True)
class Job:
    offer: Offer
    path: CartPath
    distance: float
    value: float


def latest_intercept(estimate):
    # Includes the lower end of the controller's interception offsets.
    return estimate.descending_crossing(BANDS[0] - .035)


def earliest_ready(arm, now):
    if arm.task is None:
        return now
    if arm.reset.plan is not None:
        return max(now, arm.reset.readings['reset_end_s'] + .04)
    # A task scheduled to catch occupies the hand through its minimum dwell
    # and opening time. Refine the reservation once tactile contact arrives.
    release = arm.release_at if arm.release_at is not None else arm.nominal + .772
    return max(now, release + .32)


def path_clearance(paths, now):
    if len(paths) < 2:
        return np.inf
    end = max([now, *(path.curve.x[-1] for path in paths if path.curve is not None)])
    stamps = np.linspace(now, end, max(2, int(np.ceil((end - now) / .025)) + 1))

    separation = np.linalg.norm(paths[0].positions(stamps) - paths[1].positions(stamps), axis=1)
    return float(np.min(separation))


def job_options(data, now, slot, track, arm, *, continuous=False, arc_candidates=None):
    cart = arm.cart
    current = data.qpos[cart.qadr].copy()
    palm = arm.capture()
    estimate = track.estimate
    arc = tuple(arc_offers(estimate, now)) if arc_candidates is None else tuple(arc_candidates)
    parked = cart.path
    near = arm_offer(estimate, now, slot, arm.index, arm.view.offset_xy, palm, current, parked.goal, ())
    jobs = []
    if near is not None:
        jobs.append(Job(near, parked, 0., .94 - 2.5 * near.value))
    for hit, point, band_cost in arc:
        target = point[:2] - local_palm_xy(point[2])
        path = cart.propose(data, now, hit, target, continuous=continuous)
        if path is None:
            path = parked
        if path.curve is not None and path.curve.x[-1] + .06 > hit:
            continue
        residual = np.linalg.norm(target - path.goal)
        if residual > .145:
            continue
        distance = float(np.linalg.norm(path.goal - current))
        room = max(.01, hit - now - .12)
        # Degree of use of the chassis velocity / acceleration budgets.
        effort = path.drive_budget_fraction if path is not parked else None
        if effort is None:
            effort = max(1.875 * distance / (ObservedBase.speed_limit * room),
                         5.774 * distance / (ObservedBase.accel_limit * room**2))
        _, incoming = estimate.at(hit)
        arm_change = np.linalg.norm(point - palm - np.r_[path.goal - current, 0.])
        cost = (2.2 * residual + .31 * effort + .63 * band_cost + .78 * arm_change
                + .065 * max(0., -incoming[2] - 3.3))
        offer = Offer(slot, arm.index, hit, point, 'arc', float(cost))
        jobs.append(Job(offer, path, distance, float(1. - cost)))
    return sorted(jobs, key=lambda job: (-job.value, job.offer.hit))[:2]


def optimistic_reach(data, now, arm, track, *, ready_s=None, diagnostics=None):
    """A conservative rejection test using an optimistic travel upper bound."""
    cart, estimate = arm.cart, track.estimate
    ready = earliest_ready(arm, now) if ready_s is None else ready_s
    current = data.qpos[cart.qadr] if arm.task is None else cart.path.goal
    # Wide height sampling makes the rejection test more permissive than the
    # actual three-band QP search. It never uses the launcher's true target.
    reachable = False
    for height in np.linspace(.71, 1.065, 9):
        hit = estimate.descending_crossing(height)
        record = None if diagnostics is None else dict(height_m=float(height), intercept_s=hit)
        if record is not None:
            diagnostics.append(record)
        if hit is None:
            if record is not None:
                record.update(stage='no_crossing')
            continue
        if hit - ready < OPTIMISTIC_INTERCEPT_LEAD_S:
            if record is not None:
                record.update(stage='reserved_or_late', time_slack_s=hit - ready - OPTIMISTIC_INTERCEPT_LEAD_S,
                              time_slack_if_idle_s=hit - now - OPTIMISTIC_INTERCEPT_LEAD_S)
            continue
        point, _ = estimate.at(hit)
        target = point[:2] - local_palm_xy(height)
        clipped = np.clip(target, cart.limits[:, 0], cart.limits[:, 1])
        allowance = .19
        rail_error = np.linalg.norm(target - clipped)
        if record is not None:
            record.update(target_cart_xy_m=target.tolist(), clipped_cart_xy_m=clipped.tolist(),
                          time_slack_s=hit - ready - OPTIMISTIC_INTERCEPT_LEAD_S,
                          rail_slack_m=float(allowance - rail_error))
        if rail_error > allowance:
            if record is not None:
                record.update(stage='outside_rails')
            continue
        duration = hit - ready - .10
        travel = cart.travel_from_rest(duration)
        distance = np.linalg.norm(clipped - current)
        fits = distance <= travel + allowance
        if record is not None:
            record.update(stage='fits_optimistic_bound' if fits else 'cart_travel_shortfall',
                          motion_room_s=duration, cart_capacity_m=float(travel), cart_distance_m=float(distance),
                          travel_slack_m=float(travel + allowance - distance))
        if fits:
            if diagnostics is None:
                return True
            reachable = True
    return reachable


class FlightDispatcher:
    collection_wait_s = .10

    def __init__(self, policy):
        if policy not in ('greedy', 'window'):
            raise ValueError('Unknown dispatch policy')
        self.policy = policy
        self.last_options = {}

    @staticmethod
    def log(flight, now, state, reason, arm=None, **details):
        row = flight.row
        log = row.setdefault('decision_log', [])
        if log and (log[-1]['state'], log[-1]['reason']) == (state, reason):
            return
        decision = dict(time_s=now, state=state, reason=reason)
        if arm is not None:
            decision['arm'] = arm
        log.append(dict(decision, **details))

    def abandon(self, flight, now, reason, **details):
        if flight.assigned or flight.abandoned:
            return
        flight.abandoned = True
        flight.row.update(abandoned_s=now, abandoned_reason=reason)
        self.log(flight, now, 'abandoned', reason, **details)

    def select(self, data, now, candidates, arms, flights):
        self.last_options = {}
        if not candidates:
            return []
        idle = [arm for arm in arms if arm.task is None]
        paths = [arm.cart.path for arm in arms]
        required = CART_CLEARANCE_M + .025
        if len(arms) == 2:
            positions = [data.qpos[arm.cart.qadr] for arm in arms]
            required = min(required, np.linalg.norm(positions[0] - positions[1]) - .005)
        options = {arm.index: {} for arm in idle}
        for arm in idle:
            for slot, track in candidates.items():
                jobs = self.options_for(data, now, slot, track, arm)
                if jobs:
                    options[arm.index][slot] = jobs
                    row = flights[slot].row
                    row['candidate_carts_seen'] = sorted(set(row.get('candidate_carts_seen', ())) | {arm.index})
        for slot in candidates:
            if sum(slot in by_ball for by_ball in options.values()) > 1:
                flights[slot].row['both_carts_feasible'] = True
        self.last_options = options.copy()
        if self.policy == 'greedy':
            return self.greedy(candidates, options, paths, now, required)
        return self.match(candidates, options, paths, now, required, flights)

    def options_for(self, data, now, slot, track, arm, *, continuous=False):
        return job_options(data, now, slot, track, arm, continuous=continuous)

    @staticmethod
    def greedy(candidates, options, paths, now, required):
        assignments = []
        route = paths.copy()
        for slot in sorted(candidates, key=lambda key: (candidates[key].first_estimate.time, key)):
            choices = [job for by_ball in options.values() for job in by_ball.get(slot, ())]
            choices.sort(key=lambda job: (job.distance, -job.value))
            for job in choices:
                trial = route.copy()
                trial[job.offer.arm] = job.path
                if path_clearance(trial, now) >= required:
                    assignments.append(job)
                    route = trial
                    del options[job.offer.arm]
                    break
        return assignments

    def match(self, candidates, options, paths, now, required, flights):
        if not options:
            return []
        feasible = [job for by_ball in options.values() for jobs in by_ball.values() for job in jobs]
        if not feasible:
            return []
        eligible = {job.offer.slot for job in feasible}
        if len(eligible) == 1 and len(paths) > 1:
            slot = next(iter(eligible))
            margin = max(job.offer.hit - job.path.curve.x[-1] - .12
                         if job.path.drive_budget_fraction is not None else
                         job.offer.hit - now - .12 - max(1.875 * job.distance / ObservedBase.speed_limit,
                                                        np.sqrt(5.774 * job.distance / ObservedBase.accel_limit))
                         for job in feasible)
            if margin > .13 and now - candidates[slot].first_estimate.time < self.collection_wait_s - 1.e-9:
                self.log(flights[slot], now, 'deferred', 'collecting_burst')
                return []
        menus = [[None, *(job for jobs in by_ball.values() for job in jobs)] for by_ball in options.values()]
        best_score = 0.
        best = []
        for subset in product(*menus):
            chosen = [job for job in subset if job is not None]
            if len(chosen) != len({job.offer.slot for job in chosen}):
                continue
            # Leave the option of doing nothing. A strained drive / grasp with
            # little expected return can consume an entire hand reservation.
            score = sum(job.value - .32 - .022 * (job.offer.hit - now) for job in chosen)
            if score <= best_score:
                continue
            trial = paths.copy()
            for job in chosen:
                trial[job.offer.arm] = job.path
            if path_clearance(trial, now) >= required:
                best_score, best = score, chosen
        return best

    def decide_remaining(self, data, now, candidates, arms, flights):
        for slot, track in candidates.items():
            flight = flights[slot]
            if flight.assigned:
                continue
            log = flight.row.get('decision_log', ())
            if log and log[-1]['time_s'] == now:
                continue
            estimate = track.estimate
            deadline = latest_intercept(estimate)
            # Wait for at least six delivered frames to commit an early skip.
            if len(track.frames) < 6:
                self.log(flight, now, 'deferred', 'refining_track')
                continue
            if deadline is None or deadline - now < .11:
                self.abandon(flight, now, 'window_closed')
            elif all(earliest_ready(arm, now) + OPTIMISTIC_INTERCEPT_LEAD_S > deadline for arm in arms):
                self.abandon(flight, now, 'arms_occupied')
            elif not any(optimistic_reach(data, now, arm, track) for arm in arms):
                self.abandon(flight, now, 'outside_reach_in_time')
            else:
                self.log(flight, now, 'deferred', 'waiting_for_safe_slot')
