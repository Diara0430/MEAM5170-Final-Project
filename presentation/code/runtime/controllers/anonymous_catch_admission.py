"""Decide when a camera track is a candidate for an airborne catch."""

from collections import deque
from dataclasses import dataclass

import numpy as np


# The descending bands and lookahead are the two-cart dispatcher's existing
# values. The frontal envelope is permissive until the motion planner can test
# the actual palm plane and base position.
BANDS_M = (.760, .880, 1.020)
ARC_LEAD_S = (.16, 1.15)
FRONT_LEAD_S = np.linspace(.12, .40, 8)
FRONT_HEIGHT_M = (BANDS_M[0] - .14, BANDS_M[-1] + .14)
MAX_OBSERVATION_AGE_S = .060
NEAR_FLOOR_M = .055
CONTACT_RADIUS_M = .12
CONTACT_SEPARATION_M = .035
CONTACT_FRAGMENT_WINDOW_S = .24
EPS = 1.e-9


@dataclass(frozen=True)
class Touch:
    time_s: float
    position: np.ndarray


def in_catch_window(estimate, now):
    """Check plausible timing at a reachable height, before robot planning."""
    for height in BANDS_M:
        hit = estimate.descending_crossing(height)
        if hit is not None and ARC_LEAD_S[0] - EPS <= hit - now <= ARC_LEAD_S[1] + EPS:
            return True
    for lead in FRONT_LEAD_S:
        position, velocity = estimate.at(now + lead)
        if (velocity[0] < -.05 and abs(velocity[2]) <= 1.15
                and FRONT_HEIGHT_M[0] <= position[2] <= FRONT_HEIGHT_M[1]):
            return True
    return False


class CatchAdmission:
    """Apply geometry and sensor-age checks before passing tracks to allocation."""

    def __init__(self):
        self._touched = set()
        self._grounded = set()
        self._contacts = deque()
        self._now = -np.inf

    def evaluate(self, now, tracks, touches=()):
        """Return per-track decisions using only delivered history and tactile points."""
        if not np.isfinite(now) or now < self._now:
            raise ValueError('Admission time must not run backwards')
        self._now = now
        self._grounded.intersection_update(tracks)
        self._touched.intersection_update(tracks)
        for touch in touches:
            position = np.asarray(touch.position, dtype=float)
            if (not np.isfinite(touch.time_s) or touch.time_s > now + EPS
                    or position.shape != (3,) or not np.isfinite(position).all()):
                raise ValueError('A tactile point must have been delivered before admission')
            self._contacts.append(Touch(touch.time_s, position.copy()))
            candidates = sorted((float(np.linalg.norm(track.motion.at(touch.time_s)[0] - position)), key)
                                for key, track in tracks.items() if track.motion is not None
                                and -EPS <= now - track.frames[-1][0] <= MAX_OBSERVATION_AGE_S + EPS)
            if (candidates and candidates[0][0] <= CONTACT_RADIUS_M
                    and (len(candidates) == 1 or candidates[1][0] - candidates[0][0] >= CONTACT_SEPARATION_M)):
                self._touched.add(candidates[0][1])
        self._contacts = deque(touch for touch in self._contacts
                               if now - touch.time_s <= CONTACT_FRAGMENT_WINDOW_S + EPS)

        decisions = {}
        for key, track in tracks.items():
            stamp, point = track.frames[-1]
            if stamp > now + EPS or (track.estimate is not None and track.estimate.time > now + EPS):
                raise ValueError('Admission received a future camera observation')
            if point[2] <= NEAR_FLOOR_M:
                self._grounded.add(key)
            birth_s, birth_position = track.first_observation
            if any(-EPS <= birth_s - touch.time_s <= CONTACT_FRAGMENT_WINDOW_S
                   and np.linalg.norm(birth_position - touch.position) <= CONTACT_RADIUS_M
                   for touch in self._contacts):
                self._touched.add(key)
            if track.estimate is None:
                continue
            if key in self._touched:
                decision = 'tactile_exclusion'
            elif key in self._grounded:
                decision = 'near_floor_history'
            elif now - stamp > MAX_OBSERVATION_AGE_S + EPS:
                decision = 'stale_observation'
            elif not in_catch_window(track.estimate, now):
                decision = 'outside_catch_window'
            else:
                decision = 'admitted'
            decisions[key] = decision
        return decisions
