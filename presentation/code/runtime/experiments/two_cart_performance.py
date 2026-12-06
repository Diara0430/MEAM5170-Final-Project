"""Experimental grasp-aware dispatch and observed approach shaping."""

import argparse
from dataclasses import replace
import json

from experiments.dual_burst import ArmController, run_episode
from experiments.dual_burst_dispatch import Offer
from experiments.two_cart_arrival_margin import ArrivalMarginDispatcher
from experiments.two_cart_catch import TwoCartWorld
from experiments.two_cart_dispatch import Job
from experiments.two_cart_grasp_quality import NEUTRAL_QUALITY, qualified_catch_probability


class PerformanceArm(ArmController):
    def assign(self, flight, offer, now):
        super().assign(flight, offer, now)
        if offer.mode == 'arc':
            self.mpc.approach = replace(self.mpc.approach, tilt=True)


class PerformanceDispatcher(ArrivalMarginDispatcher):
    collection_wait_s = .060

    def __init__(self):
        super().__init__()
        self.policy = 'performance'
        self.quality_decisions = []
        self.quality_rejections = set()

    def options_for(self, data, now, slot, track, arm, *, continuous=False):
        jobs = super().options_for(data, now, slot, track, arm, continuous=continuous)
        scored = []
        for job in jobs:
            probability = qualified_catch_probability(track.estimate, job.offer)
            scored.append(replace(job, value=job.value + .68 * (probability - NEUTRAL_QUALITY)))
        return sorted(scored, key=lambda job: (-job.value, job.offer.hit))

    def check_transition(self, data, now, old_slot, trigger, companion, arms, flights):
        allowed, margins = super().check_transition(data, now, old_slot, trigger, companion, arms, flights)
        # Only gate one-for-one switches. Keep the inherited joint score and
        # arrival checks when the proposal gives both carts a feasible task.
        if not allowed or companion is not None:
            return allowed, margins
        arm = arms[trigger.offer.arm]
        if arm.base.mode != 'arc' or trigger.offer.mode != 'arc':
            return True, margins
        old, incoming = flights[old_slot], flights[trigger.offer.slot]
        point, _ = old.track.estimate.at(arm.nominal)
        prior = Offer(old_slot, arm.index, arm.nominal, point, arm.base.mode, old.row['dispatch_value'])
        old_quality = qualified_catch_probability(old.track.estimate, prior)
        new_quality = qualified_catch_probability(incoming.track.estimate, trigger.offer)
        if old_quality == new_quality == NEUTRAL_QUALITY:
            return True, margins
        if new_quality >= old_quality + .030:
            return True, margins
        keep = Job(prior, arm.cart.path, 0., prior.value)
        if self.reserve(data, now, arm, keep, old) < -.015:
            return True, margins
        key = old_slot, trigger.offer.slot
        if key not in self.quality_rejections:
            self.quality_rejections.add(key)
            self.quality_decisions.append(dict(time_s=now, old_ball_id=old_slot, trigger_ball_id=trigger.offer.slot,
                                               state='vetoed_switch', prior_quality=old_quality,
                                               trigger_quality=new_quality))
        return False, margins


class PerformanceWorld(TwoCartWorld):
    def __init__(self, count, balls):
        super().__init__(count, balls, policy='performance', dispatcher=PerformanceDispatcher(),
                         arm_class=PerformanceArm)

    def assign_job(self, now, job, flight, *, transfer=None):
        super().assign_job(now, job, flight, transfer=transfer)
        flight.row['estimated_grasp_quality'] = qualified_catch_probability(flight.track.estimate, job.offer)

    def finish_episode(self, now, flights):
        return dict(super().finish_episode(now, flights), quality_decisions=self.dispatcher.quality_decisions)


def run_performance(episode, *, save=None):
    return run_episode(episode, 2, save=save, make_world=PerformanceWorld)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=10401)
    parser.add_argument('--save', default='two_cart_performance_demo')
    args = parser.parse_args()
    from experiments.two_cart_performance_showcase import make_showcase
    episode = make_showcase(args.seed, (0., 0., -9.81), .002)
    result = run_performance(episode, save=args.save)
    print(json.dumps({key: result[key] for key in ('duration_s', 'ball_count', 'qualified', 'held',
                                                  'cart_paths_m', 'arm_collisions', 'cart_collision_steps')}), flush=True)


if __name__ == '__main__':
    main()
