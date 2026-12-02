"""Paired physical comparison of mobile-arm dispatch policies on the same arrivals."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
import json

import numpy as np

from experiments.dual_burst_validation import (
    EPS, GRAVITY, PHYSICS_STEP_S, _overlapping_holds, audit, counts, launch_summary,
)
from experiments.learned_velocity_match import ROOT
from experiments.two_cart_catch import run_two_cart
from experiments.two_cart_launches import EVAL_SEEDS, make_episode


SYSTEMS = {
    "single": (1, "window"),
    "dual_greedy": (2, "greedy"),
    "dual_window": (2, "window"),
}
DEFAULT_SEEDS = EVAL_SEEDS[:8]


def audit_dispatch(episode, result, arm_count, policy):
    audit(episode, result)
    if (result["arm_count"], result["cart_count"], result["policy"]) != (arm_count, arm_count, policy):
        raise ValueError("The recorded scene or dispatch mode disagrees with the treatment")
    paths = result["cart_paths_m"]
    if len(paths) != arm_count or not np.all(np.isfinite(paths)) or min(paths) < 0.:
        raise ValueError("Each cart needs a finite world-frame odometer")
    abandonments = Counter()
    for row in result["shots"]:
        log = row.get("decision_log", [])
        previous = row["forecast_s"]
        for decision in log:
            stamp = decision["time_s"]
            if previous is None or stamp < previous - EPS or stamp > episode.duration_s + EPS:
                raise ValueError(f"A dispatch decision used unavailable data for ball {row['id']}")
            previous = stamp

        abandoned_at = row.get("abandoned_s")
        abandoned_reason = row.get("abandoned_reason")
        terminal = [decision for decision in log if decision["state"] in ("assigned", "abandoned")]
        if abandoned_at is not None:
            abandonments[abandoned_reason] += 1
            if (not abandoned_reason or row["assignment_s"] is not None or row["reason"] != "abandoned"
                    or len(terminal) != 1 or log[-1] != terminal[0]
                    or terminal[0]["state"] != "abandoned" or terminal[0]["reason"] != abandoned_reason
                    or abs(terminal[0]["time_s"] - abandoned_at) > EPS):
                raise ValueError(f"An abandoned ball has conflicting dispatch data for ball {row['id']}")
        elif row["assignment_s"] is not None:
            if (abandoned_reason is not None or len(terminal) != 1 or log[-1] != terminal[0]
                    or terminal[0]["state"] != "assigned" or terminal[0].get("arm") != row["arm"]
                    or abs(terminal[0]["time_s"] - row["assignment_s"]) > EPS):
                raise ValueError(f"An assigned ball needs one matching cart reservation for ball {row['id']}")
        elif terminal or abandoned_reason is not None:
            raise ValueError(f"Terminal dispatch state has no event timestamp for ball {row['id']}")
    if dict(abandonments) != result["abandonment"]:
        raise ValueError("Abandonment reasons disagree with the per-ball dispatch log")


def summarize_system(results, duration_s):
    by_burst, by_kind, by_outcome = defaultdict(list), defaultdict(list), defaultdict(Counter)
    all_rows, overlap = [], []
    for result in results:
        groups = defaultdict(list)
        overlap.extend(_overlapping_holds(result))
        for row in result["shots"]:
            all_rows.append(row)
            by_kind[row["kind"]].append(row)
            groups[row["group"]].append(row)
        for rows in groups.values():
            size = len(rows)
            by_burst[size].extend(rows)
            by_outcome[size][sum(row["qualified"] for row in rows)] += 1

    summary = counts(all_rows, duration_s)
    abandoned = [row for row in all_rows if row.get("abandoned_s") is not None]
    spacing = [result["min_cart_spacing_m"] for result in results if result["min_cart_spacing_m"] is not None]
    qualified_contacts = [row["contact_ball"] for row in all_rows
                          if row["qualified"] and row.get("contact_ball") is not None]
    cart_paths = np.asarray([result["cart_paths_m"] for result in results], dtype=float)
    summary.update(
        abandoned=len(abandoned),
        abandonment=dict(Counter(row["abandoned_reason"] for row in abandoned)),
        abandonment_by_flight_kind={kind: dict(Counter(row["abandoned_reason"] for row in rows
                                                      if row.get("abandoned_s") is not None))
                                   for kind, rows in by_kind.items()},
        deferred_balls=sum(any(decision["state"] == "deferred" for decision in row.get("decision_log", []))
                           for row in all_rows),
        decision_events=dict(Counter(decision["state"] for row in all_rows for decision in row.get("decision_log", []))),
        by_burst_size={str(size): dict(**counts(rows, duration_s), groups=sum(by_outcome[size].values()),
                                     group_counts_by_qualified=dict(by_outcome[size]))
                       for size, rows in sorted(by_burst.items())},
        by_flight_kind={kind: counts(rows, duration_s) for kind, rows in by_kind.items()},
        by_cart={str(cart): dict(**counts([row for row in all_rows if row["arm"] == cart], duration_s),
                                 travel_m=float(cart_paths[:, cart].sum()),
                                 mean_episode_travel_m=float(cart_paths[:, cart].mean()))
                 for cart in range(cart_paths.shape[1])},
        total_cart_travel_m=float(cart_paths.sum()),
        min_cart_spacing_m=min(spacing) if spacing else None,
        cart_collision_steps=sum(result["cart_collision_steps"] for result in results),
        arm_collision_steps=sum(result["arm_collisions"] for result in results),
        collision_rejections=sum(result["collision_rejections"] for result in results),
        route_corrections_blocked=sum(result["route_corrections_blocked"] for result in results),
        max_concurrent_assignments=max(result["max_concurrent"] for result in results),
        max_observed_unassigned=max(result["max_observed_unassigned"] for result in results),
        qualified_contact_spread_xyz_m=np.ptp(qualified_contacts, axis=0).tolist() if qualified_contacts else None,
        overlapping_qualified_holds=len(overlap), overlapping_qualified_hold_pairs=overlap,
    )
    return summary


def coverage(episodes):
    overview = launch_summary(episodes)
    ordinary = [shot["target"] for episode in episodes for shot in episode["launcher"] if shot["kind"] != "outlier"]
    groups = Counter(len({shot["index"] for shot in episode["launcher"] if shot["group"] == group})
                     for episode in episodes for group in {shot["group"] for shot in episode["launcher"]})
    launch_gaps = [second["launch_s"] - first["launch_s"] for episode in episodes
                   for first, second in zip(episode["launcher"], episode["launcher"][1:])
                   if first["group"] == second["group"]]
    overview.update(ordinary_target_spread_xyz_m=np.ptp(ordinary, axis=0).tolist(),
                    nominal_intercept_height_m=[min(p[2] for p in ordinary), max(p[2] for p in ordinary)],
                    by_burst_size=dict(groups), minimum_intra_burst_launch_gap_s=min(launch_gaps))
    return overview


def compare(episodes, baseline, candidate, durations, draws):
    changes = np.asarray([episode[candidate]["qualified"] - episode[baseline]["qualified"] for episode in episodes])
    distribution = 60. * changes[draws].sum(axis=1) / durations[draws].sum(axis=1)
    pairs = [(left, right) for episode in episodes
             for left, right in zip(episode[baseline]["shots"], episode[candidate]["shots"])]
    transitions = Counter((left["qualified"], right["qualified"]) for left, right in pairs)
    return dict(net_qualified=int(changes.sum()), extra_qualified=transitions[0, 1], lost_qualified=transitions[1, 0],
                delta_qualified_per_minute=float(60. * changes.sum() / durations.sum()),
                paired_episode_bootstrap_95_per_minute=np.quantile(distribution, [.025, .975]).tolist(),
                candidate_abandoned_baseline_qualified=sum(bool(left["qualified"]) and right["reason"] == "abandoned"
                                                          for left, right in pairs),
                baseline_abandoned_candidate_qualified=sum(left["reason"] == "abandoned" and bool(right["qualified"])
                                                          for left, right in pairs))


def summarize(episodes):
    durations = np.asarray([episode["duration_s"] for episode in episodes])
    duration = float(durations.sum())
    draws = np.random.default_rng(24691).integers(len(episodes), size=(10000, len(episodes)))
    return dict(seeds=[episode["seed"] for episode in episodes], common_duration_s=duration,
                launch_geometry=coverage(episodes),
                policies={name: summarize_system([episode[name] for episode in episodes], duration) for name in SYSTEMS},
                paired={f"{candidate}_vs_{baseline}": compare(episodes, baseline, candidate, durations, draws)
                        for baseline, candidate in combinations(SYSTEMS, 2)},
                episodes=episodes)


def validate(seeds, *, blocks=6, output="two_cart_validation"):
    episodes = []
    treatments = tuple(SYSTEMS)
    for index, seed in enumerate(seeds):
        episode = make_episode(seed, GRAVITY, PHYSICS_STEP_S, blocks=blocks)
        offset = index % len(treatments)
        order = treatments[offset:] + treatments[:offset]
        report = dict(seed=seed, duration_s=episode.duration_s, run_order=order,
                      launcher=[asdict(launch) for launch in episode.launches])
        for name in order:
            arm_count, policy = SYSTEMS[name]
            result = run_two_cart(episode, arm_count, policy=policy)
            audit_dispatch(episode, result, arm_count, policy)
            report[name] = result
        episodes.append(report)
        outcomes = ", ".join(f"{name} {report[name]['qualified']}" for name in treatments)
        print(f"Triplet {index + 1}/{len(seeds)}, seed {seed}, {outcomes}", flush=True)
    report = summarize(episodes)
    filename = output if output.endswith(".json") else f"{output}.json"
    (ROOT / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Qualified catches per minute", {name: record["qualified_per_minute"]
                                          for name, record in report["policies"].items()}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--output", default="two_cart_validation", help="JSON filename in the run directory")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique nonnegative integers")
    validate(args.seeds, blocks=args.blocks, output=args.output)
