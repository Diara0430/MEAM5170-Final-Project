"""Pair two-cart timing gates on new conflict and general far-field flight tapes."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import combinations, permutations
import json
from numbers import Integral

import numpy as np

from experiments.dual_burst import CAMERA_PERIOD
from experiments.dual_burst_validation import EPS, GRAVITY, PHYSICS_STEP_S, audit
from experiments.learned_velocity_match import ROOT
from experiments.two_cart_catch import run_two_cart
from experiments.two_cart_conflict_launches import make_episode as make_conflict_episode
from experiments.two_cart_launches import make_episode as make_broad_episode
from experiments.two_cart_reassign_validation import _audit_events, conflict_pairs, treatment_summary
from experiments.two_cart_validation import audit_dispatch, compare, coverage


POLICIES = ("window", "reassign", "margin")
ORDERS = tuple(permutations(POLICIES))
CONFLICT_SEEDS = tuple(range(9811, 9823))
BROAD_SEEDS = tuple(range(9851, 9855))
DEFAULT_SEEDS = tuple(seed for index, broad in enumerate(BROAD_SEEDS)
                      for seed in (*CONFLICT_SEEDS[3 * index:3 * index + 3], broad))
COHORTS = ("conflict", "broad")
# Leaving out two permutations with different slots balances the four broad
# tapes as closely as possible. The conflict cohort cycles through all six.
COHORT_ORDERS = {"conflict": ORDERS, "broad": tuple(ORDERS[i] for i in (1, 2, 4, 5))}
CART_TICK_FIELDS = (
    "camera_ticks", "idle_ticks", "idle_feasible_ticks", "idle_feasible_unassigned_ticks",
    "idle_no_feasible_ticks", "idle_no_delivered_track_ticks", "assigned_ticks",
)


def audit_dispatch_telemetry(result):
    carts = result.get("cart_dispatch")
    if carts is not None:
        if len(carts) != 2 or {cart["arm"] for cart in carts} != {0, 1}:
            raise ValueError("Dispatch telemetry must identify both carts exactly once")
        for cart in carts:
            values = [cart[name] for name in CART_TICK_FIELDS]
            if any(not isinstance(value, Integral) or value < 0 for value in values):
                raise ValueError("Dispatch telemetry must use nonnegative camera tick counts")
            if (not cart["idle_feasible_unassigned_ticks"] <= cart["idle_feasible_ticks"] <=
                    cart["idle_ticks"] <= cart["camera_ticks"] or
                    any(cart[name] > cart["idle_ticks"] for name in
                        ("idle_no_feasible_ticks", "idle_no_delivered_track_ticks")) or
                    cart["assigned_ticks"] > cart["camera_ticks"]):
                raise ValueError("An idle assignment or opportunity exceeds its camera tick count")

    rows = {row["id"]: row for row in result["shots"]}
    for decision in result.get("margin_decisions", ()):
        stamp = decision["time_s"]
        if not np.isfinite(stamp) or stamp > result["duration_s"] + EPS:
            raise ValueError("A recorded arrival-margin decision is outside the episode")
        for key in ("old_ball_id", "trigger_ball_id"):
            ball = rows.get(decision[key])
            if ball is None or ball["forecast_s"] is None or stamp < ball["forecast_s"] - EPS:
                raise ValueError("An arrival-margin decision used a ball before its delivered forecast")
        margins = decision.get("arrival_margins_s") or {}
        if any(str(arm) not in ("0", "1") or (value is not None and not np.isfinite(value))
               for arm, value in margins.items()):
            raise ValueError("Arrival margins must identify a cart and have finite seconds or no estimate")


def audit_trial(episode, result, policy):
    audit_dispatch_telemetry(result)
    if policy == "window":
        audit_dispatch(episode, result, 2, policy)
        return
    audit(episode, result)
    if (result["arm_count"], result["cart_count"], result["policy"]) != (2, 2, policy):
        raise ValueError("The trial must use the requested policy and two independent carts")
    travel = result["cart_paths_m"]
    if len(travel) != 2 or not np.all(np.isfinite(travel)) or min(travel) < 0.:
        raise ValueError("Each cart needs a finite nonnegative world-frame odometer")
    rows = {row["id"]: row for row in result["shots"]}
    for row in rows.values():
        _audit_events(row, rows, episode.duration_s, result["arm_count"])
    abandoned = Counter(row["abandoned_reason"] for row in rows.values() if row.get("abandoned_s") is not None)
    if dict(abandoned) != result["abandonment"]:
        raise ValueError("Abandonment counts disagree with the causal decision log")


def cart_assignment_tallies(results, cart):
    episodes_without_assignment = 0
    identified_balls = set()
    attempted = 0
    for result in results:
        any_attempt = False
        for row in result["shots"]:
            attempts = sum(entry["arm"] == cart for entry in row.get("attempts", ())) + (row["arm"] == cart)
            if attempts:
                attempted += attempts
                any_attempt = True
                identified_balls.add((result["seed"], row["id"]))
        episodes_without_assignment += not any_attempt
    return dict(assignments_including_prior_attempts=attempted, distinct_balls_attempted=len(identified_balls),
                episodes_without_assignment=episodes_without_assignment,
                episodes_under_5_cm_travel=sum(result["cart_paths_m"][cart] < .05 for result in results))


def combine_cart_dispatch(records):
    if not records:
        return None
    counts = {field: int(sum(record[field] for record in records)) for field in CART_TICK_FIELDS}
    opportunities = counts["idle_feasible_ticks"]
    unused = counts["idle_feasible_unassigned_ticks"]
    counts.update(idle_feasible_unassigned_time_s=unused * CAMERA_PERIOD,
                  idle_feasible_unassigned_fraction=None if opportunities == 0 else unused / opportunities)
    return counts


def margin_distribution(values):
    finite = [float(seconds) for seconds in values if seconds is not None]
    if not finite:
        return dict(count=0, median_s=None, range_s=None)
    return dict(count=len(finite), median_s=float(np.median(finite)), range_s=[min(finite), max(finite)])


def margin_summary(results, strategic_events):
    evaluations = [record for result in results for record in result.get("margin_decisions", ())]
    states = sorted({record["state"] for record in evaluations})
    assigned = [row for result in results for row in result["shots"] if row["arm"] is not None]
    return dict(
        episodes_recording_decisions=sum("margin_decisions" in result for result in results),
        evaluated_decisions=len(evaluations),
        state_counts=dict(Counter(record["state"] for record in evaluations)),
        reasons_by_state={
            state: dict(Counter(record["reason"] for record in evaluations if record["state"] == state))
            for state in states
        },
        assigned_ball_arrival_margin_s={str(cart): margin_distribution(
            row.get("arrival_margin_s") for row in assigned if row["arm"] == cart)
            for cart in range(2)},
        changed_assignment_arrival_margin_s={str(cart): margin_distribution(
            (event.get("arrival_margins_s") or {}).get(str(cart)) for event in strategic_events)
            for cart in range(2)},
    )


def treatment(results, duration_s):
    stats = treatment_summary(results, duration_s)
    cart_records = [record for result in results for record in result.get("cart_dispatch", ())]
    for cart in range(2):
        cart_stats = stats["by_cart"][str(cart)]
        cart_stats.update(cart_assignment_tallies(results, cart))
        cart_stats["dispatch"] = combine_cart_dispatch([record for record in cart_records if record["arm"] == cart])
    stats["dispatch"] = combine_cart_dispatch(cart_records)
    stats["dispatch_telemetry_episodes"] = sum("cart_dispatch" in result for result in results)
    stats["arrival_margin"] = margin_summary(results, stats["strategic_events"])
    return stats


def cluster_draws(episodes):
    rng = np.random.default_rng(15239)
    strata = [np.array([i for i, episode in enumerate(episodes) if episode["cohort"] == cohort])
              for cohort in COHORTS]
    strata = [indices for indices in strata if len(indices)]
    return np.concatenate([rng.choice(indices, size=(10000, len(indices))) for indices in strata], axis=1)


def paired_summary(episodes):
    durations = np.array([episode["duration_s"] for episode in episodes])
    duration = float(durations.sum())
    draws = cluster_draws(episodes)
    geometry = coverage(episodes)
    gaps = [second["launch_s"] - first["launch_s"] for episode in episodes
            for first, second in conflict_pairs(episode["launcher"])]
    geometry["designed_conflict_pairs"] = len(gaps)
    geometry["conflict_launch_gap_range_s"] = [min(gaps), max(gaps)] if gaps else None
    return dict(seeds=[episode["seed"] for episode in episodes], common_duration_s=duration,
                launch_geometry=geometry,
                policies={policy: treatment([episode[policy] for episode in episodes], duration) for policy in POLICIES},
                paired={f"{candidate}_vs_{baseline}": compare(episodes, baseline, candidate, durations, draws)
                        for baseline, candidate in combinations(POLICIES, 2)})


def summarize(episodes):
    report = paired_summary(episodes)
    report["dispatch_measurement"] = dict(
        camera_period_s=CAMERA_PERIOD,
        idle_feasible="An idle cart has an individually admissible job with the other cart's committed route.",
        idle_feasible_unassigned="Such a cart receives no assignment on that camera tick.",
    )
    report["by_cohort"] = {}
    for cohort in COHORTS:
        subset = [episode for episode in episodes if episode["cohort"] == cohort]
        if subset:
            report["by_cohort"][cohort] = paired_summary(subset)
    report["episodes"] = episodes
    return report


def validate(seeds, *, broad_seeds=BROAD_SEEDS, blocks=6, output="two_cart_margin_validation"):
    episodes, cohort_counts = [], Counter()
    for index, seed in enumerate(seeds):
        cohort = "broad" if seed in broad_seeds else "conflict"
        launcher = make_broad_episode if cohort == "broad" else make_conflict_episode
        order = COHORT_ORDERS[cohort][cohort_counts[cohort] % len(COHORT_ORDERS[cohort])]
        cohort_counts[cohort] += 1
        episode = launcher(seed, GRAVITY, PHYSICS_STEP_S, blocks=blocks)
        result = dict(seed=seed, cohort=cohort, duration_s=episode.duration_s, run_order=order,
                      launcher=[asdict(launch) for launch in episode.launches])
        for policy in order:
            trial = run_two_cart(episode, 2, policy=policy)
            audit_trial(episode, trial, policy)
            result[policy] = trial
        episodes.append(result)
        outcomes = ", ".join(f"{policy} {result[policy]['qualified']}" for policy in POLICIES)
        print(f"Triplet {index + 1}/{len(seeds)}, {cohort} seed {seed}, {outcomes}", flush=True)
    report = summarize(episodes)
    filename = output if output.endswith(".json") else f"{output}.json"
    (ROOT / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Qualified catches per minute", {policy: outcome["qualified_per_minute"]
                                          for policy, outcome in report["policies"].items()}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--broad-seeds", type=int, nargs="*", default=None)
    parser.add_argument("--blocks", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--output", default="two_cart_margin_validation", help="JSON filename in the run directory")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique nonnegative integers")
    broad_seeds = set(args.seeds) & set(BROAD_SEEDS) if args.broad_seeds is None else set(args.broad_seeds)
    if not broad_seeds <= set(args.seeds):
        parser.error("Every broad seed must also be selected with --seeds")
    validate(args.seeds, broad_seeds=broad_seeds, blocks=args.blocks, output=args.output)
