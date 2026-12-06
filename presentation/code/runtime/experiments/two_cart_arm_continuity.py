"""Prefer an existing feasible intercept with more arm acceleration reserve."""

import time

import numpy as np

from experiments.dual_burst import run_episode
from experiments.two_cart_catch import TwoCartWorld
from experiments.two_cart_performance import PerformanceArm, PerformanceDispatcher, PerformanceWorld


class ArmContinuitySelector:
    """Compare the two lowest-cost feasible QPs near the same catch time."""

    max_intercept_shift_s = .040
    min_improvement_rad_s2 = .12

    def __init__(self):
        self.active_reference = None
        self.proposed = None
        self.comparisons = 0
        self.deadline_skips = 0

    @staticmethod
    def loads(plan, active_acceleration):
        peak = max(float(np.max(np.abs(plan.first))), float(np.max(np.abs(plan.second))))
        jump = float(np.max(np.abs(plan.first - active_acceleration)))
        return peak, jump

    def choose(self, data, now, first, second, deadline):
        if (self.active_reference is None or
                abs(first.intercept_time - second.intercept_time) > self.max_intercept_shift_s):
            return first
        if time.perf_counter() >= deadline - .0004:
            self.deadline_skips += 1
            return first
        active_acceleration = self.active_reference.reference(first.observation_time)[2]
        first_peak, first_jump = self.loads(first, active_acceleration)
        second_peak, second_jump = self.loads(second, active_acceleration)
        reserve_gain = first_peak - second_peak
        continuity_gain = first_jump - second_jump
        self.comparisons += 1
        if (reserve_gain < -.15 or continuity_gain < -.30 or
                .55 * reserve_gain + .45 * continuity_gain < self.min_improvement_rad_s2):
            return first
        self.proposed = second
        return second


class ContinuityArm(PerformanceArm):
    def assign(self, flight, offer, now):
        super().assign(flight, offer, now)
        self.continuity = ArmContinuitySelector()
        self.mpc.contact_selector = self.continuity

    def plan(self, data, now):
        selector = self.continuity
        selector.active_reference = self.reference
        selector.proposed = None
        super().plan(data, now)
        row = self.task.row
        row['continuity_comparisons'] = row.get('continuity_comparisons', 0) + selector.comparisons
        row['continuity_deadline_skips'] = row.get('continuity_deadline_skips', 0) + selector.deadline_skips
        selector.comparisons = selector.deadline_skips = 0
        if selector.proposed is not None and self.pending is selector.proposed:
            row['continuity_alternatives_accepted'] = row.get('continuity_alternatives_accepted', 0) + 1


class ContinuityWorld(PerformanceWorld):
    def __init__(self, count, balls):
        TwoCartWorld.__init__(self, count, balls, policy='performance', dispatcher=PerformanceDispatcher(),
                              arm_class=ContinuityArm)


def run_continuity(episode, *, save=None):
    return run_episode(episode, 2, save=save, make_world=ContinuityWorld)
