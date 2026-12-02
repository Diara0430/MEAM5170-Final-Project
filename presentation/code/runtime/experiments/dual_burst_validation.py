"""Paired throughput evaluation of shared-cart single- and dual-arm catches."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import combinations
import json

import numpy as np

from experiments.dual_burst import run_episode
from experiments.dual_burst_launches import EVAL_SEEDS, make_episode
from experiments.learned_velocity_match import ROOT


GRAVITY = (0., 0., -9.81)
PHYSICS_STEP_S = .002
CAMERA_LATENCY_S = .020
STABLE_HOLD_START_S = .300
EPS = 1.e-8
POLICIES = {1: "single", 2: "dual"}


def violations(row):
    return [name for name, failed in (
        ("acceleration", row["peak_accel"] > 4.), ("speed", row["peak_speed"] > 1.),
        ("joint_range", row["joint_margin_rad"] < 0.), ("force", row["force_fraction"] > 1.000001),
        ("inter_arm_contact", row["arm_collision"]),
    ) if failed]


def audit(episode, result):
    rows = result["shots"]
    if (result["seed"] != episode.seed or result["duration_s"] != episode.duration_s
            or len(rows) != len(episode.launches)):
        raise ValueError("Both systems must use the same launch sequence and scoring window")
    for launch, row in zip(episode.launches, rows):
        if (row["id"], row["launch_s"], row["group"], tuple(row["target"])) != (
            launch.index, launch.launch_s, launch.group, launch.target,
        ):
            raise ValueError("The recorded launcher differs from the paired input")
        first, forecast, assigned, plan = (row[key] for key in (
            "first_observation_s", "forecast_s", "assignment_s", "plan_s",
        ))
        last = row.get("last_observation_s")
        times = (first, forecast, assigned, plan)
        for earlier, later in zip((launch.launch_s, *times), times):
            if later is not None and (earlier is None or later < earlier - EPS):
                raise ValueError(f"Causal ordering violated for seed {episode.seed}, ball {launch.index}")
        if forecast is not None and (row["first_prediction_frames"] < 4 or (last is not None and (
            last < first - EPS or last + CAMERA_LATENCY_S > forecast + EPS
        ))):
            raise ValueError("Prediction must use at least four delivered camera observations")
        if assigned is not None and row.get("cart_request_s") is not None and row["cart_request_s"] < assigned - EPS:
            raise ValueError("A cart move was requested before this ball was assigned")
        if (row["arm"] is None) != (assigned is None) or (row["arm"] is not None and not (
            0 <= row["arm"] < result["arm_count"]
        )):
            raise ValueError("Each assigned ball must use one of the available arms")
        expected = row["held"] and not violations(row)
        if bool(row["qualified"]) != bool(expected):
            raise ValueError("Qualified flag disagrees with the seven-axis checks")
        if row["held"] and (plan is None or row["contact_s"] is None or row["release_s"] is None):
            raise ValueError("A held ball must have an observed plan and measured hold window")
    if sum(row["qualified"] for row in rows) != result["qualified"]:
        raise ValueError("Episode total disagrees with per-ball qualification")


def _median(values):
    return float(np.median(values)) if values else None


def counts(rows, duration_s):
    qualified = sum(row["qualified"] for row in rows)
    forecasted = [row for row in rows if row["forecast_s"] is not None]
    assigned = [row for row in rows if row["assignment_s"] is not None]
    planned = [row for row in rows if row["plan_s"] is not None]
    return dict(
        launched=len(rows), observed=len(forecasted), assigned=len(assigned), planned=len(planned),
        contacted=sum(row["contact_s"] is not None for row in rows), held=sum(row["held"] for row in rows),
        qualified=qualified, qualified_per_minute=60. * qualified / duration_s,
        median_launch_to_forecast_s=_median([row["forecast_s"] - row["launch_s"] for row in forecasted]),
        median_forecast_to_assignment_s=_median([row["assignment_s"] - row["forecast_s"] for row in assigned]),
        median_assignment_to_plan_s=_median([row["plan_s"] - row["assignment_s"] for row in planned]),
        unassigned_busy_at_first_forecast=sum(row["busy_at_forecast"] and row["arm"] is None for row in forecasted),
        arm_deadline_misses=sum(row.get("arm_deadline_misses") or 0 for row in rows),
        qp_overruns=sum(row["qp_overruns"] for row in rows),
        cross_ball_contact_steps=sum(row.get("cross_ball_contact_steps", 0) for row in rows),
        completed_resets=sum(row.get("reset_end_error_rad") is not None for row in rows),
        held_limit_violations=dict(Counter(name for row in rows if row["held"] for name in violations(row))),
        outcomes=dict(Counter(row["reason"] for row in rows)),
    )


def _overlapping_holds(result):
    qualified = [row for row in result["shots"] if row["qualified"]]
    pairs = []
    for first, second in combinations(qualified, 2):
        if first["arm"] == second["arm"]:
            continue
        start = max(first["contact_s"], second["contact_s"]) + STABLE_HOLD_START_S
        end = min(first["release_s"], second["release_s"])
        if end > start + EPS:
            pairs.append(dict(seed=result["seed"], balls=[first["id"], second["id"]],
                              arms=[first["arm"], second["arm"]], start_s=start, end_s=end, overlap_s=end - start,
                              same_burst=first["group"] == second["group"]))
    return pairs


def policy_summary(results, duration_s):
    by_size = {1: [], 2: [], 3: []}
    by_kind = {kind: [] for kind in ("arc", "flat", "rising")}
    burst_outcomes = {size: Counter() for size in by_size}
    overlap = []
    all_rows = []
    for result in results:
        groups = {}
        overlap.extend(_overlapping_holds(result))
        for row in result["shots"]:
            all_rows.append(row)
            by_kind[row["kind"]].append(row)
            groups.setdefault(row["group"], []).append(row)
        for group in groups.values():
            size = len(group)
            by_size[size].extend(group)
            burst_outcomes[size][sum(row["qualified"] for row in group)] += 1
    phases = counts(all_rows, duration_s)
    phases.update(
        by_burst_size={str(size): dict(**counts(rows, duration_s),
                                     groups=sum(burst_outcomes[size].values()),
                                     group_counts_by_qualified=dict(burst_outcomes[size])) for size, rows in by_size.items()},
        by_arm={str(arm + 1): counts([row for row in all_rows if row["arm"] == arm], duration_s)
                for arm in range(results[0]["arm_count"])},
        by_flight_kind={kind: counts(rows, duration_s) for kind, rows in by_kind.items() if rows},
        arm_collision_steps=sum(result["arm_collisions"] for result in results),
        collision_rejections=sum(result["collision_rejections"] for result in results),
        max_concurrent_assignments=max(result["max_concurrent"] for result in results),
        max_observed_unassigned=max(result["max_observed_unassigned"] for result in results),
        max_cart_excursion_m=max(result["max_cart_excursion_m"] for result in results),
        overlapping_qualified_holds=len(overlap), overlapping_qualified_hold_pairs=overlap,
    )
    qualified_contacts = [row["contact_ball"] for row in all_rows
                          if row["qualified"] and row.get("contact_ball") is not None]
    velocities = [row["contact_ball_velocity"] for row in all_rows if row.get("contact_ball_velocity") is not None]
    phases["qualified_contact_spread_xyz_m"] = np.ptp(qualified_contacts, axis=0).tolist() if qualified_contacts else None
    if velocities:
        horizontal = np.linalg.norm(np.asarray(velocities)[:, :2], axis=1)
        phases["contact_horizontal_speed_range_m_s"] = [float(horizontal.min()), float(horizontal.max())]
    return phases


def launch_summary(pairs):
    bursts = []
    launches = [shot for pair in pairs for shot in pair["launcher"]]
    for pair in pairs:
        by_group = {}
        for shot in pair["launcher"]:
            by_group.setdefault(shot["group"], []).append(shot["launch_s"])
        bursts.extend(stamps[-1] - stamps[0] for stamps in by_group.values() if len(stamps) > 1)
    return dict(
        total_launches=len(launches), multi_ball_groups=len(bursts),
        burst_launch_span_s=None if not bursts else [min(bursts), max(bursts)],
        target_spread_xyz_m=np.ptp([shot["target"] for shot in launches], axis=0).tolist(),
        by_kind=dict(Counter(shot["kind"] for shot in launches)),
        by_bearing=dict(Counter("front" if abs(shot["heading_deg"]) < 45 else
                                "side" if abs(shot["heading_deg"]) < 135 else "rear" for shot in launches)),
    )


def summarize(pairs, straight):
    durations = np.array([pair["duration_s"] for pair in pairs])
    duration = float(durations.sum())
    results = {name: [pair[name] for pair in pairs] for name in POLICIES.values()}
    summary = {name: policy_summary(records, duration) for name, records in results.items()}
    differences = np.array([pair["dual"]["qualified"] - pair["single"]["qualified"] for pair in pairs])
    draws = np.random.default_rng(9171).integers(len(pairs), size=(10000, len(pairs)))
    bootstrap_per_minute = 60. * differences[draws].sum(axis=1) / durations[draws].sum(axis=1)
    transitions = Counter((single["qualified"], dual["qualified"]) for pair in pairs
                          for single, dual in zip(pair["single"]["shots"], pair["dual"]["shots"]))
    paired = dict(
        net_qualified=int(differences.sum()), extra_qualified=transitions[0, 1], lost_qualified=transitions[1, 0],
        delta_qualified_per_minute=float(60. * differences.sum() / duration),
        paired_episode_bootstrap_95_per_minute=np.quantile(bootstrap_per_minute, [.025, .975]).tolist(),
    )
    return dict(straight=straight, seeds=[pair["seed"] for pair in pairs], common_duration_s=duration,
                launch_geometry=launch_summary(pairs), policies=summary, paired=paired, episodes=pairs)


def validate(seeds, *, straight=False, blocks=6, output="dual_burst_validation"):
    pairs = []
    for index, seed in enumerate(seeds):
        episode = make_episode(seed, GRAVITY, PHYSICS_STEP_S, straight=straight, blocks=blocks)
        order = (1, 2) if index % 2 == 0 else (2, 1)
        pair = dict(seed=seed, duration_s=episode.duration_s, run_order=[POLICIES[arms] for arms in order],
                    launcher=[asdict(launch) for launch in episode.launches])
        for arms in order:
            result = run_episode(episode, arms)
            audit(episode, result)
            pair[POLICIES[arms]] = result
        pairs.append(pair)
        print(f"Pair {index + 1}/{len(seeds)} seed {seed}: "
              f"{pair['single']['qualified']} single, {pair['dual']['qualified']} dual", flush=True)
    report = summarize(pairs, straight)
    filename = output if output.endswith(".json") else f"{output}.json"
    (ROOT / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    outcomes = {name: report["policies"][name]["qualified_per_minute"] for name in POLICIES.values()}
    print("Qualified catches per minute", outcomes, report["paired"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=EVAL_SEEDS)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--straight", action="store_true", help="mix horizontal/rising single-ball launches")
    parser.add_argument("--output", default="dual_burst_validation", help="JSON filename in the run directory")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique nonnegative integers")
    validate(args.seeds, straight=args.straight, blocks=args.blocks, output=args.output)
