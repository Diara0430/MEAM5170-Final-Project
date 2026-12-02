"""Random flight and launch-time fixtures for paired mobile catching trials."""

from dataclasses import dataclass

import numpy as np


HOME_CENTER = (.41004893, -.015, .91542323)
LANES = (-.34, .34)
DEMO_SEED = 7801
EVAL_SEEDS = tuple(range(7611, 7623))
_HEIGHTS = (.760, .880, 1.020)
_HORIZONTAL_REACH = (.485, .425, .320)
_LAUNCH_HEIGHT = ((.11, .30), (.16, .42), (.23, .66))
_DESCENT_SPEED = ((3.15, 3.55), (3.56, 3.99), (3.84, 4.40))


@dataclass(frozen=True)
class BurstLaunch:
    index: int
    launch_s: float
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    target: tuple[float, float, float]
    target_s: float
    group: int
    heading_deg: float
    kind: str
    lane: int


@dataclass(frozen=True)
class BurstEpisode:
    seed: int
    duration_s: float
    launches: tuple[BurstLaunch, ...]


def _on_grid(seconds, timestep):
    return round(seconds / timestep) * timestep


def _heading(rng, sector):
    if sector == 0:
        return float(rng.uniform(-38., 38.))
    if sector == 1:
        return float(rng.uniform(59., 119.))
    if sector == 2:
        return float(rng.choice((-1., 1.)) * rng.uniform(146., 178.))
    return float(rng.uniform(-119., -59.))


def _arc(rng, target, band, heading, gravity, timestep):
    launch_z = rng.uniform(*_LAUNCH_HEIGHT[band])
    downward_speed = rng.uniform(*_DESCENT_SPEED[band])
    g = -gravity[2]
    # Choose the apex band first, then solve for the descending flight time.
    duration = (downward_speed + np.sqrt(downward_speed**2 + 2. * g * (target[2] - launch_z))) / g
    duration = _on_grid(duration, timestep)
    angle = np.deg2rad(heading)
    distance = rng.uniform(.55, .88)
    launch = np.r_[target[:2] + distance * np.array([np.cos(angle), np.sin(angle)]), launch_z]
    velocity = (target - launch) / duration - .5 * gravity * (duration + timestep)
    return launch, velocity, duration


def _straight(rng, target, rising, gravity, timestep, *, dense=False):
    angle_limit = 36. if dense else 16.
    heading = float(rng.uniform(-angle_limit, angle_limit))
    duration = _on_grid(rng.uniform(.302, .332) if rising else rng.uniform(.326, .348), timestep)
    speed = rng.uniform(1.65, 2.60) if dense else rng.uniform(2.20, 2.45)
    vertical = rng.uniform(.28, .50) if rising else rng.uniform(-.04, .055)
    if dense:
        # Keep the physical launch above the floor even for a low rising trial.
        if target[2] <= .065:
            raise ValueError('Short flight target must clear the floor')
        g = -gravity[2]
        b = vertical - .5 * g * timestep
        maximum = (-b + np.sqrt(b * b + 2. * g * (target[2] - .065))) / g
        duration = min(duration, np.floor(maximum / timestep) * timestep)
        if duration < timestep:
            raise ValueError('Short flight has no valid launch step above the floor')
    angle = np.deg2rad(heading)
    intercept_velocity = np.array([-speed * np.cos(angle), -speed * np.sin(angle), vertical])
    launch = target - duration * intercept_velocity + .5 * gravity * duration * (duration - timestep)
    return launch, intercept_velocity - duration * gravity, duration, heading


def _separate_in_flight(shot, other, gravity, timestep):
    shared_time = min(shot.target_s, other.target_s) - shot.launch_s
    if shared_time < 0.:
        return True
    age = shot.launch_s - other.launch_s
    other_position = np.asarray(other.position) + age * np.asarray(other.velocity)
    other_position += .5 * gravity * age * (age + timestep)
    difference = np.asarray(shot.position) - other_position
    relative_velocity = np.asarray(shot.velocity) - other.velocity - age * gravity
    # Gravity cancels between the two already launched balls.
    speed_squared = relative_velocity @ relative_velocity
    closest = np.clip(-(difference @ relative_velocity) / max(speed_squared, 1.e-12), 0., shared_time)
    return np.linalg.norm(difference + closest * relative_velocity) >= .065


def make_episode(seed, gravity, timestep, *, center=HOME_CENTER, lanes=LANES, blocks=6,
                 straight=False, dense_straight=False):
    """Build one fixed random episode; the launcher keeps all metadata private.

    The same world launch times and states are replayed for each arm count.
    A burst's nominal contacts share a nearby cart position, while separate
    heights and bearings let the balls arrive within different catch windows.
    """
    center = np.asarray(center, dtype=float)
    gravity = np.asarray(gravity, dtype=float)
    lanes = tuple(lanes)
    if (center.shape != (3,) or gravity.shape != (3,) or len(lanes) != 2
            or not np.isfinite(np.r_[center, gravity, lanes, timestep]).all()
            or gravity[2] >= 0. or not 0. < timestep <= .025 or not 1 <= blocks <= 20
            or (straight and dense_straight)):
        raise ValueError("Expected a finite scene and one to twenty launch blocks")

    rng = np.random.default_rng(seed)
    group_sizes = np.tile(rng.permutation((1, 2, 3)), (blocks + 2) // 3)[:blocks]
    rng.shuffle(group_sizes)
    total = int(group_sizes.sum())
    sectors = np.arange(total) % 4
    rng.shuffle(sectors)
    bands = np.arange(total) % len(_HEIGHTS)
    rng.shuffle(bands)
    phase = rng.uniform(-np.pi, np.pi)
    turn = rng.choice((-1., 1.))
    launches = []
    group_start = rng.uniform(.22, .48)
    straight_count = 0
    arc_count = 0
    prior_anchor = None
    lane_anchors = [center + [0., y, 0.] for y in lanes]
    for group, count in enumerate(group_sizes):
        # Bounded adjacent cart goals keep late catches possible from either lane.
        phase += turn * rng.uniform(.70, 1.32)
        cart = np.array([.19 + .22 * np.cos(phase), .19 * np.sin(phase)])
        cart += rng.uniform(-.030, .030, size=2)
        lane_order = [*rng.permutation(2), int(rng.integers(2))]
        launch_s = group_start
        group_items = []
        for slot in range(count):
            index = len(launches)
            dense_job = dense_straight and slot == count - 1
            lane = (seed + group) % 2 if dense_job else int(lane_order[slot])
            band = int(bands[index])
            target = center + [cart[0] + _HORIZONTAL_REACH[band] - HOME_CENTER[0],
                               cart[1] + lanes[lane], _HEIGHTS[band] - HOME_CENTER[2]]
            target[:2] += rng.uniform(-.025, .025, size=2)
            stamp = _on_grid(launch_s, timestep)
            if dense_job:
                rising = bool((seed + straight_count) % 2)
                straight_count += 1
                target = lane_anchors[lane] + rng.uniform(-1., 1., 3) * [.045, .040, .033]
                target[2] += .022 if rising else -.010
                kind = "rising" if rising else "flat"
            elif straight and count == 1 and prior_anchor is not None:
                rising = bool((seed + straight_count) % 2)
                straight_count += 1
                # Short flights test the already reachable neighborhood of the
                # previous burst instead of requiring a new long cart traverse.
                target = prior_anchor + rng.uniform(-1., 1., 3) * [.025, .027, .026]
                target[2] += .027 if rising else -.010
                kind = "rising" if rising else "flat"
            else:
                kind = "arc"
            for _ in range(30):
                if kind == "arc":
                    sector = (seed + arc_count) % 4 if dense_straight else sectors[index]
                    heading = _heading(rng, sector)
                    position, velocity, flight = _arc(rng, target, band, heading, gravity, timestep)
                else:
                    position, velocity, flight, heading = _straight(rng, target, rising, gravity, timestep, dense=dense_job)
                trial = BurstLaunch(index, stamp, tuple(map(float, position)), tuple(map(float, velocity)),
                                    tuple(map(float, target)), stamp + flight, group, heading, kind, lane)
                if all(_separate_in_flight(trial, other, gravity, timestep) for other in group_items):
                    break
            else:
                raise ValueError("Random burst geometry intersects another free-flight path")
            launches.append(trial)
            group_items.append(trial)
            if dense_straight and kind == "arc":
                arc_count += 1
            lower, upper = (.230, .350) if dense_straight and slot == count - 2 else (.090, .185)
            launch_s += rng.uniform(lower, upper)
        if dense_straight:
            for shot in group_items:
                if shot.kind == 'arc':
                    lane_anchors[shot.lane] = np.asarray(shot.target)
        prior_anchor = np.asarray(group_items[0].target)
        group_start += rng.uniform(2.30, 2.67)
    duration = _on_grid(max(shot.target_s for shot in launches) + 1.85, timestep)
    return BurstEpisode(int(seed), duration, tuple(launches))
