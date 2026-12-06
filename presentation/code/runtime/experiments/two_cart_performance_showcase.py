"""Calibrated wide multi-cart showcase; independent from the evaluation cohort."""

import numpy as np

from experiments.dual_burst_launches import BurstEpisode, BurstLaunch, _on_grid, _separate_in_flight
from experiments.two_cart_launches import HEIGHTS, PALM_X


# Each group keeps the two flight paths separate and gives the previous balls
# time to finish their physical dwell and opening. Values configure the launcher.
_STOPS = (
    ((.04, -.72, 0, -18.),),
    ((.22, -.89, 0, -42.), (.15, .82, 0, -27.)),
    ((.46, .99, 1, -62.), (.51, -1.06, 0, -20.)),
    ((.76, -.91, 1, -30.), (.57, 1.16, 0, -66.), (.69, -1.25, 0, 40.)),
    ((.88, .90, 2, -41.), (.95, -.68, 0, -55.)),
    ((.67, -.96, 0, -31.), (.68, .71, 1, -71.)),
    ((.42, -.76, 0, -53.), (.50, .94, 0, -20.)),
)


def make_showcase(seed, gravity, timestep):
    rng = np.random.default_rng(seed)
    gravity = np.asarray(gravity, dtype=float)
    launches = []
    group_start = float(rng.uniform(.30, .40))
    for group, specifications in enumerate(_STOPS):
        group_items = []
        launch_s = group_start
        for x, y, band, heading_center in specifications:
            target = np.array([x + PALM_X[band], y - .015, HEIGHTS[band]])
            target[:2] += rng.uniform(-.023, .023, 2)
            stamp = _on_grid(launch_s, timestep)
            for _ in range(45):
                heading = float(heading_center + rng.uniform(-11., 11.))
                direction = np.deg2rad(heading)
                distance = rng.uniform(.38, .68)
                launch_z = rng.uniform(.13, .25)
                downward = (3.22, 3.69, 3.98)[band] + rng.uniform(-.19, .19)
                g = -gravity[2]
                duration = _on_grid((downward + np.sqrt(downward**2 + 2. * g * (target[2] - launch_z))) / g, timestep)
                position = np.array([target[0] + distance * np.cos(direction),
                                     target[1] + distance * np.sin(direction), launch_z])
                velocity = (target - position) / duration - .5 * gravity * (duration + timestep)
                shot = BurstLaunch(len(launches), stamp, tuple(map(float, position)), tuple(map(float, velocity)),
                                   tuple(map(float, target)), stamp + duration, group, heading, 'arc', int(y > 0.))
                if all(_separate_in_flight(shot, other, gravity, timestep) for other in group_items):
                    break
            else:
                raise ValueError('The calibrated launcher produced intersecting flight paths')
            group_items.append(shot)
            launches.append(shot)
            launch_s += float(rng.uniform(.104, .182))
        group_start += float(rng.uniform(2.78, 3.04))
    duration = _on_grid(max(launch.target_s for launch in launches) + 2.82, timestep)
    return BurstEpisode(int(seed), duration, tuple(launches))
