"""Seeded two-cart episodes with late information about overlapping catch jobs."""

import numpy as np

from experiments.dual_burst_launches import BurstEpisode, BurstLaunch, _heading, _on_grid, _separate_in_flight
from experiments.two_cart_launches import HEIGHTS, PALM_X, ballistic_arc


EVAL_SEEDS = tuple(range(9311, 9323))
DEMO_SEED = 9401
CONFLICT_GROUPS = (0, 1, 2, 3, 5)
_STATION_X_M = (-.04, .17, .31, .54, .93, .53)


def _timed_arc(rng, target, heading, gravity, timestep, flight_window):
    duration = _on_grid(rng.uniform(*flight_window), timestep)
    distance = rng.uniform(.38, .63)
    bearing = np.deg2rad(heading)
    start_z = rng.uniform(.080, .170)
    start = np.array([target[0] + distance * np.cos(bearing),
                      target[1] + distance * np.sin(bearing), start_z])
    velocity = (target - start) / duration - .5 * gravity * (duration + timestep)
    return tuple(map(float, start)), tuple(map(float, velocity)), duration


def _append(arrivals, group_items, rng, group, lane, kind, band, target, launch_s,
            sector, gravity, timestep, flight_window=None):
    """Resample the heading/distance if two balls would meet in free flight."""
    for _ in range(80):
        heading = _heading(rng, sector)
        if flight_window is None:
            p, v, duration = ballistic_arc(rng, target, band, heading, gravity, timestep,
                                           short=kind == 'outlier')
        else:
            p, v, duration = _timed_arc(rng, target, heading, gravity, timestep, flight_window)
        shot = BurstLaunch(len(arrivals), launch_s, p, v, tuple(map(float, target)),
                           launch_s + duration, group, heading, kind, lane)
        if all(_separate_in_flight(shot, other, gravity, timestep) for other in group_items):
            arrivals.append(shot)
            group_items.append(shot)
            return
    raise ValueError('Could not find separated flight paths inside a launch burst')


def make_episode(seed, gravity, timestep, *, blocks=6):
    """Prepare physical arrivals, keeping all role and target labels on the launcher.

    Most bursts first show both carts a long lead-time job near the middle.
    A later landing on one side competes for the same reservation window. The
    two jobs arrive much closer than a hand can catch, hold, and release.
    """
    gravity = np.asarray(gravity, dtype=float)
    if (gravity.shape != (3,) or not np.isfinite(gravity).all() or gravity[2] >= 0.
            or not np.isfinite(timestep) or not 0. < timestep <= .025 or not 1 <= blocks <= 6):
        raise ValueError('Expected downward gravity, a finite step, and one to six bursts')
    rng = np.random.default_rng(seed)
    starts = np.r_[rng.uniform(.25, .47), rng.uniform(2.59, 2.91, blocks - 1)].cumsum()
    sectors = rng.permutation(np.tile(np.arange(4), 6))
    side_order = rng.permutation(np.tile(np.arange(2), 3))
    mirror_x = rng.choice((-1., 1.))
    arrivals = []

    def add(items, group, lane, kind, band, xy, stamp, flight_window=None):
        target = np.r_[xy, HEIGHTS[band]]
        _append(arrivals, items, rng, group, lane, kind, band, target, _on_grid(stamp, timestep),
                int(sectors[len(arrivals)]), gravity, timestep, flight_window)

    for group, start in enumerate(starts):
        station_x = float(mirror_x * _STATION_X_M[group] + rng.uniform(-.035, .035))
        lane = (int(side_order[0]) + CONFLICT_GROUPS.index(group)) % 2 if group in CONFLICT_GROUPS else int(side_order[group])
        side = 2 * lane - 1
        items = []
        if group in CONFLICT_GROUPS:
            central = [station_x + PALM_X[2] + rng.uniform(-.034, .034), -.015 + side * rng.uniform(.031, .048)]
            add(items, group, lane, 'contested', 2, central, start, (1.130, 1.190))

            # The later job belongs to the side favored by the first job's
            # small bias. Alternate after a random starting side so a cart
            # completing the middle job can encounter the next exclusive one.
            next_s = start + rng.uniform(.137, .176)
            band = int(rng.integers(3))
            exclusive = [station_x + PALM_X[band] + rng.uniform(-.075, .075), side * rng.uniform(.58, .73)]
            add(items, group, lane, 'exclusive', band, exclusive, next_s, (.865, .986))

            band = int(rng.integers(3))
            next_s += rng.uniform(.072, .142)
            if group == 2:
                remote = [float(rng.choice((-1., 1.)) * rng.uniform(2.45, 2.70)), side * rng.uniform(.88, 1.30)]
                add(items, group, lane, 'outlier', band, remote, next_s)
            else:
                extra = [station_x + PALM_X[band] + float(rng.choice((-1., 1.)) * rng.uniform(.16, .31)),
                         side * rng.uniform(.76, 1.15)]
                add(items, group, lane, 'extra', band, extra, next_s)
            if group == 1:
                band = int(rng.integers(3))
                extra = [station_x + PALM_X[band] + rng.uniform(-.13, .13), -side * rng.uniform(.89, 1.18)]
                add(items, group, 1 - lane, 'extra', band, extra, next_s + rng.uniform(.086, .145))
        else:
            # One broad coverage burst retains the far left/right jobs and a
            # physical short-window outlier independent of the conflict design.
            stamp = start
            for side_lane in rng.permutation(2):
                side_lane = int(side_lane)
                direction = 2 * side_lane - 1
                band = int(rng.integers(3))
                far = [station_x + PALM_X[band] + rng.uniform(-.13, .13), direction * rng.uniform(1.08, 1.33)]
                add(items, group, side_lane, 'extra', band, far, stamp, (.905, 1.055))
                stamp += rng.uniform(.078, .142)
            band = int(rng.integers(3))
            near = [station_x + PALM_X[band] + rng.uniform(-.24, .24), side * rng.uniform(.69, .87)]
            add(items, group, lane, 'extra', band, near, stamp)
            band = int(rng.integers(3))
            remote = [float(rng.choice((-1., 1.)) * rng.uniform(2.45, 2.70)), side * rng.uniform(1.08, 1.38)]
            add(items, group, lane, 'outlier', band, remote, stamp + rng.uniform(.083, .151))

    duration = _on_grid(max(shot.target_s for shot in arrivals) + 1.88, timestep)
    return BurstEpisode(int(seed), duration, tuple(arrivals))
