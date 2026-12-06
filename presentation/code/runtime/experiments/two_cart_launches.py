"""Seeded, irregular arrivals for a pair of independent mobile catching robots."""

import numpy as np

from experiments.dual_burst_launches import BurstEpisode, BurstLaunch, _heading, _on_grid, _separate_in_flight


EVAL_SEEDS = tuple(range(8811, 8823))
DEMO_SEED = 8901
LANE_Y = np.array([-.75, .75])
HEIGHTS = np.array([.760, .880, 1.020])
PALM_X = np.array([.485, .425, .320])
DESCENT_SPEED = ((3.12, 3.45), (3.53, 3.91), (3.82, 4.19))

# Nominal cart sites used only to frame the launcher. Each vehicle has to
# infer the actual intercept from camera data, and can serve either lane.
CART_X = ((.09, -.25), (.39, .06), (.69, .35), (.99, .64), (1.31, .85), (1.02, .58))
LANE_SPREAD = (.05, .16, .29, .52, .54, .30)


def ballistic_arc(rng, target, band, heading, gravity, step, *, short=False):
    if short:
        duration = _on_grid(rng.uniform(.46, .58), step)
        launch_height = rng.uniform(.51, .71)
        distance = rng.uniform(.42, .57)
    else:
        launch_height = rng.uniform(.11, .25)
        downward = rng.uniform(*DESCENT_SPEED[band])
        g = -gravity[2]
        duration = _on_grid((downward + np.sqrt(downward**2 + 2. * g * (target[2] - launch_height))) / g, step)
        distance = rng.uniform(.37, .69)
    angle = np.deg2rad(heading)
    position = np.array([target[0] + distance * np.cos(angle), target[1] + distance * np.sin(angle), launch_height])
    # MuJoCo advances velocity before position on the 2 ms integration step.
    velocity = (target - position) / duration - .5 * gravity * (duration + step)
    return tuple(map(float, position)), tuple(map(float, velocity)), duration


def make_episode(seed, gravity, timestep, *, blocks=6):
    """Return a reproducible physical tape with competing and unreachable balls.

    The lane, nominal intercept and outlier class are descriptive launcher
    data. Neither cart receives them from its simulated camera.
    """
    g = np.asarray(gravity, dtype=float)
    if (g.shape != (3,) or not np.isfinite(g).all() or g[2] >= 0.
            or not np.isfinite(timestep) or not 0. < timestep <= .025 or not 1 <= blocks <= 6):
        raise ValueError("Expected finite gravity, the physics period, and one to six burst groups")
    rng = np.random.default_rng(seed)
    starts = np.r_[rng.uniform(.25, .49), rng.uniform(2.53, 3.05, blocks - 1)].cumsum()
    sectors = np.tile(rng.permutation(4), 6)
    bands = np.tile(rng.permutation(3), 8)
    rng.shuffle(sectors)
    rng.shuffle(bands)
    arrivals = []
    for group, start in enumerate(starts):
        cart_xy = np.column_stack((CART_X[group], LANE_Y + np.sign(LANE_Y) * LANE_SPREAD[group]))
        cart_xy += rng.uniform(-1., 1., (2, 2)) * [.022, .028]
        contested_lane = int(rng.integers(2))
        # Both outer stations receive a usable arc. Extra balls create a
        # same-lane deadline conflict or a short, physically unreachable branch.
        group_jobs = [(0, "outer"), (1, "outer"), (contested_lane, "competing")]
        if group in (1, 4):
            group_jobs.append((contested_lane, "outlier"))
        rng.shuffle(group_jobs)
        group_items = []
        stamp = float(start)
        for lane, job in group_jobs:
            index = len(arrivals)
            center_option = job == 'competing' and group in (0, 1, 5)
            band = 2 if center_option else int(bands[index])
            target = np.r_[cart_xy[lane] + [PALM_X[band], -.015], HEIGHTS[band]]
            target[:2] += rng.uniform(-.022, .022, 2)
            short = job == "outlier"
            if short:
                # This is farther forward than a cart at its x slide limit
                # can catch with the calibrated hand reach.
                target[0] = rng.uniform(2.47, 2.67)
                target[1] -= np.sign(LANE_Y[lane]) * rng.uniform(.05, .23)
            elif center_option:
                # Some conflicts lie in the overlap between the carts' reachable
                # neighborhoods, so either vehicle can be a plausible choice.
                target[:2] = [np.mean(cart_xy[:, 0]) + PALM_X[band] + rng.uniform(-.055, .055),
                              rng.uniform(-.075, .075)]
            elif job == "competing":
                # Competing near-side balls arrive in the same service window.
                # The inward shift occasionally lets the second cart take over.
                target[0] += rng.uniform(.14, .30) * rng.choice((1., -1.))
                target[1] -= np.sign(LANE_Y[lane]) * rng.uniform(.18, .39)
            launch_s = _on_grid(stamp, timestep)
            for _ in range(40):
                heading = _heading(rng, int(sectors[index]))
                position, velocity, flight_s = ballistic_arc(rng, target, band, heading, g, timestep, short=short)
                candidate = BurstLaunch(index, launch_s, position, velocity, tuple(map(float, target)),
                                        launch_s + flight_s, group, heading, "outlier" if short else "arc", lane)
                if all(_separate_in_flight(candidate, shot, g, timestep) for shot in group_items):
                    break
            else:
                raise ValueError("Ballistic paths intersect before the nominal catch")
            arrivals.append(candidate)
            group_items.append(candidate)
            stamp += rng.uniform(.065, .151)
    duration_s = _on_grid(max(shot.target_s for shot in arrivals) + 1.88, timestep)
    return BurstEpisode(int(seed), duration_s, tuple(arrivals))
