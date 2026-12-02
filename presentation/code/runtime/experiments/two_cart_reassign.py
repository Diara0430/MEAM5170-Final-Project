"""Reconsider one uncontacted reservation after a new camera track arrives."""

from dataclasses import dataclass

import numpy as np

from experiments.two_cart_dispatch import FlightDispatcher, Job, path_clearance
from scene_setup.two_cart_scene import CART_CLEARANCE_M


@dataclass(frozen=True)
class Reallocation:
    old_arm: int
    old_slot: int
    trigger: Job
    companion: Job | None
    gain: float
    trigger_carts: tuple
    arrival_margins_s: dict | None = None


def task_value(value, hit, now):
    return max(0., value - .18 - .022 * (hit - now))


class ReassignDispatcher(FlightDispatcher):
    def __init__(self):
        super().__init__('window')
        self.policy = 'reassign'

    @staticmethod
    def switchable(data, now, arm):
        if arm.task is None or arm.release_at is not None or arm.task.blocked:
            return False
        row = arm.task.row
        if (row['contact_s'] is not None or row.get('attempts') or now - row['assignment_s'] < .04 - 1.e-9
                or arm.nominal - now < .30 or now - getattr(arm, 'last_switch_s', -np.inf) < .14):
            return False
        cart = arm.cart
        cart_q, cart_v, _ = cart.path.reference(now)
        if (np.linalg.norm(cart_q - data.qpos[cart.qadr]) > .045
                or np.linalg.norm(cart_v - data.qvel[cart.dofs]) > .32):
            return False
        q, v = data.qpos[arm.view.world_arm_qadr], data.qvel[arm.view.world_arm_dofs]
        checker = arm.mpc.checker
        return np.max(np.abs(v)) <= .40 and arm.stop.fits(q, v, checker.lower, checker.upper)

    def reconsider(self, data, now, candidates, arms, flights):
        if not candidates or len(arms) != 2:
            return None
        changeable = [arm for arm in arms if self.switchable(data, now, arm)]
        if not changeable:
            return None
        paths = [arm.cart.path for arm in arms]
        spacing = np.linalg.norm(data.qpos[arms[0].cart.qadr] - data.qpos[arms[1].cart.qadr])
        clearance = min(CART_CLEARANCE_M + .025, spacing - .005)
        cache = {}

        def options(arm, slot, track):
            key = arm.index, slot
            if key not in cache:
                moving = arm.cart.path.curve is not None and now < arm.cart.path.curve.x[-1]
                cache[key] = self.options_for(data, now, slot, track, arm, continuous=moving)
                if cache[key] and slot in candidates:
                    row = flights[slot].row
                    considered = set(row.get('replan_candidate_carts', ()))
                    row['replan_candidate_carts'] = sorted(considered | {arm.index})
                    if arm.task is None:
                        self.last_options.setdefault(arm.index, {})[slot] = cache[key]
            return cache[key]

        def lane_clear(*jobs):
            proposed = paths.copy()
            for job in jobs:
                proposed[job.offer.arm] = job.path
            return path_clearance(proposed, now) >= clearance

        def value(job):
            return task_value(job.value, job.offer.hit, now)

        best = None
        for old in changeable:
            released = old.task
            old_slot = released.spec.index
            old_value = task_value(released.row['dispatch_value'], old.nominal, now)
            other = arms[1 - old.index]
            idle_jobs = []
            transfer_jobs = []
            if other.task is None:
                idle_jobs = [job for slot, track in candidates.items() for job in options(other, slot, track)]
                transfer_jobs = options(other, old_slot, released.track)
            locked = old_value + max((value(job) for job in idle_jobs
                                      if lane_clear(job) and self.idle_offer_ok(data, now, other, job, flights)),
                                     default=0.)
            for slot, track in candidates.items():
                observed = track.first_estimate.time
                if observed <= released.row['assignment_s'] + 1.e-9 or now - observed > .16:
                    continue
                fresh = options(old, slot, track)
                if not fresh:
                    continue
                feasible_carts = tuple(arm.index for arm in arms if options(arm, slot, track))
                companions = [None, *transfer_jobs, *(job for job in idle_jobs if job.offer.slot != slot)]
                for new in fresh:
                    if value(new) <= .045:
                        continue
                    for companion in companions:
                        handoff = companion is not None and companion.offer.slot == old_slot
                        jobs = (new,) if companion is None else (new, companion)
                        if companion is not None and value(companion) <= .025:
                            continue
                        gain = sum(value(job) for job in jobs) - locked
                        required = .085 if handoff else .145
                        if gain <= required or (best is not None and gain <= best.gain) or not lane_clear(*jobs):
                            continue
                        allowed, margins = self.check_transition(data, now, old_slot, new, companion, arms, flights)
                        if allowed:
                            best = Reallocation(old.index, old_slot, new, companion, gain, feasible_carts, margins)
        return best

    def idle_offer_ok(self, data, now, arm, job, flights):
        return job.value > .32

    def check_transition(self, data, now, old_slot, trigger, companion, arms, flights):
        return True, None
