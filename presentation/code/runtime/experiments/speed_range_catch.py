"""Continuous mobile catch trials with varied frontal speed and workspace limits."""
import argparse
import json

import numpy as np

from experiments.continuous_front_catch import CadenceViolation
from experiments.learned_velocity_match import ROOT
from experiments.mixed_mobile_observed_catch import SHOTS as BASE_SHOTS
from experiments.mixed_mobile_observed_catch import run_sequence


SPEED_GROUPS = ((1.15, 1.38), (1.48, 1.75), (1.82, 2.12), (2.20, 2.60))
LEFT_EDGE = (-80., .75, .49, .972, (.43, -.665, .105))
FAR_EDGE = (5., .92, .12, 1.016, (.73, -.090, -.025))
TRANSIT = (-8., .66, .16, .958, (.52, .445, .015))
RIGHT_EDGE = (-55., .62, .12, .818, (.26, .748, -.135))
RETURN = (-40., .66, .12, .824, (.03, .420, -.155))
ROUTE = (BASE_SHOTS[0], ("arc", LEFT_EDGE), ("arc", FAR_EDGE), ("arc", TRANSIT),
         ("arc", RIGHT_EDGE), ("arc", RETURN), BASE_SHOTS[6])
FLAT = (-5., .282, 2.30, .291304347826087, (.552, .409, .763))
RISE = (-5., .282, 2.30, .530, (.552, .409, .780))
REAR = ("arc", (-174., .55, .56, .964, (-.05504893362988894, .353, .051576766115101536)))
BENCHMARK_REAR = BASE_SHOTS[-1]
DEMO = (*ROUTE, ("short", FLAT), ("short", RISE), REAR)


def perturb_arc(kind, shot, rng):
    perturbation = rng.uniform(-1., 1., 7) * [5., .030, .022, .010, .020, .024, .013]
    launch = np.asarray(shot[:4]) + perturbation[:4]
    launch[3] = np.rint(launch[3] / .002) * .002
    return kind, (*launch.tolist(), (np.asarray(shot[4]) + perturbation[4:]).tolist())


def varied_front(template, speed, rising, rng):
    heading, duration, original_speed, vertical, point = template
    # Move the release point rather than shortening the observation window.
    # At higher horizontal speed the time from the nominal plane to the hand
    # decreases. Scale the vertical correction with that transit time.
    target_vertical = .28 if rising else 0.
    vertical = target_vertical + (vertical - target_vertical) * original_speed / speed
    heading += rng.uniform(-2., 2.)
    duration = np.rint((duration + rng.uniform(-.004, .004)) / .002) * .002
    point = np.asarray(point) + rng.uniform(-1., 1., 3) * [.009, .008, .009]
    return "short", (heading, duration, speed, vertical + rng.uniform(-.033, .033), point.tolist())


def schedule(seed, index):
    rng = np.random.default_rng(seed)
    route = [perturb_arc(kind, shot, rng) if kind == "arc" else (kind, shot)
             for kind, shot in ROUTE]
    fronts, tags = [], [None] * len(route)
    # Across eight sequences, each speed band schedules five of each front type.
    for column in range(5):
        band = (index + column) % len(SPEED_GROUPS)
        rising = bool((index // len(SPEED_GROUPS) + column) % 2)
        speed = rng.uniform(*SPEED_GROUPS[band])
        fronts.append(varied_front(RISE if rising else FLAT, speed, rising, rng))
        tags.append((band, "rising" if rising else "horizontal"))
    return [*route, *fronts, perturb_arc(*BENCHMARK_REAR, rng)], [*tags, None]


def counts(cases):
    result = dict(scheduled=len(cases), launched=0, contacted=0, held=0, qualified=0,
                  direction_matched=0, qualified_in_direction=0)
    speeds = []
    for tag, row in cases:
        if row is None:
            continue
        result["launched"] += 1
        result["held"] += row["held"]
        result["qualified"] += row["qualified"]
        measured = row["precontact_horizontal_speed_m_s"]
        if measured is not None:
            result["contacted"] += 1
            speeds.append(measured)
            if tag is not None and row["incoming_direction"] == tag[1]:
                result["direction_matched"] += 1
                result["qualified_in_direction"] += row["qualified"]
    result["measured_speed_range_m_s"] = [min(speeds), max(speeds)] if speeds else None
    return result


def summarize(sequences):
    cases, warmups = [], []
    for sequence in sequences:
        rows = sequence["results"]
        for i, tag in enumerate(sequence["groups"]):
            case = tag, rows[i] if i < len(rows) else None
            # The common approach immediately before the frontal set serves as
            # a warm-up. Its unchanged launch parameters are not held out.
            (warmups if i == len(ROUTE) - 1 else cases).append(case)
    groups = []
    for band, limits in enumerate(SPEED_GROUPS):
        selected = [(tag, row) for tag, row in cases if tag is not None and tag[0] == band]
        groups.append(dict(horizontal_speed_m_s=limits, **counts(selected),
                           horizontal=counts([(tag, row) for tag, row in selected if tag[1] == "horizontal"]),
                           rising=counts([(tag, row) for tag, row in selected if tag[1] == "rising"])))
    return dict(period_s=2.5, totals=counts(cases), warmups=counts(warmups),
                frontal_speed_groups=groups, sequences=sequences)


def validate():
    sequences = []
    for index, seed in enumerate(range(3901, 3909)):
        shots, tags = schedule(seed, index)
        error = None
        try:
            rows = run_sequence(shots, seed=seed)["results"]
        except CadenceViolation as exc:
            rows, error = exc.completed, str(exc)
        print(f"Seed {seed}: {len(rows)}/{len(shots)} launched, "
              f"{sum(row['qualified'] for row in rows)} qualified", flush=True)
        sequences.append(dict(seed=seed, launcher=shots, groups=tags, results=rows, cadence_violation=error))
    report = summarize(sequences)
    (ROOT / "speed_range_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(totals=report["totals"], frontal_speed_groups=report["frontal_speed_groups"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="run 96 new throws and 8 warm-ups over eight sequences")
    if parser.parse_args().validate:
        validate()
    else:
        run_sequence(DEMO, output_name="speed_range_catch")
