"""Admit a hand-only catch after delivered observation and localized touch."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservedTactileFallback:
    enabled: bool

    maximum_distance_m = .075
    minimum_inward_speed_m_s = .15
    minimum_frames = 4

    def decide(self, observer, *, now, first_touch, timestep, hand_only, palm_center, palm_normal):
        decision = dict(eligible=False, applied=False, decision_s=now, elapsed_s=now - first_touch)
        if not hand_only or abs(now - first_touch - timestep) > 1.e-8:
            return dict(decision, reason='no_localized_hand_touch')
        estimate = observer.estimate
        if (estimate is None or len(observer.frames) < self.minimum_frames
                or estimate.time > first_touch + 1.e-8
                or observer.frames[-1][0] + observer.latency_s > first_touch + 1.e-8):
            return dict(decision, reason='no_delivered_track')
        position, velocity = estimate.at(first_touch)
        distance = float(np.linalg.norm(position - palm_center))
        inward = float(velocity @ palm_normal)
        decision.update(distance_m=distance, inward_m_s=inward, forecast_s=float(estimate.time),
                        delivered_frames=len(observer.frames))
        if not np.isfinite(distance) or not np.isfinite(inward) or distance > self.maximum_distance_m:
            return dict(decision, reason='outside_capture_area')
        if inward < self.minimum_inward_speed_m_s:
            return dict(decision, reason='not_approaching_palm')
        return dict(decision, eligible=True, applied=self.enabled, reason='eligible')
