"""Pair two-cart dispatch policies on fresh ambiguous-then-exclusive arrivals."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import combinations, permutations
import json

import numpy as np

from experiments.dual_burst_validation import EPS, GRAVITY, PHYSICS_STEP_S, audit
from experiments.learned_velocity_match import ROOT
from experiments.two_cart_catch import run_two_cart
from experiments.two_cart_conflict_launches import EVAL_SEEDS, make_episode
from experiments.two_cart_validation import audit_dispatch, compare, coverage, summarize_system


POLICIES = ("greedy", "window", "reassign")
RUN_ORDERS = tuple(permutations(POLICIES))


def _same_stamp(first, second):
    return first is not None and second is not None and abs(first - second) <= EPS


def _trigger(rows, event, row):
    trigger_id = event.get("trigger_ball_id")
    trigger = rows.get(trigger_id)
    if trigger is None or trigger_id == row["id"]:
        raise ValueError(f"Ball {row['id']} must cite a distinct observed trigger ball")
    if not _same_stamp(event.get("trigger_forecast_s"), trigger["forecast_s"]):
        raise ValueError(f"Reassignment trigger for ball {row['id']} does not match its delivered forecast")
    if trigger["forecast_s"] > event["time_s"] + EPS:
        raise ValueError(f"Ball {row['id']} changed priority before the trigger forecast")
    return trigger


def _audit_events(row, rows, duration_s, arm_count):
    previous = row["forecast_s"]
    active_arm, active_since, first_assignment = None, None, None
    abandoned = None
    relinquished = []
    for event in row.get("decision_log", ()):
        stamp, state = event["time_s"], event["state"]
        if previous is None or not np.isfinite(stamp) or stamp < previous - EPS or stamp > duration_s + EPS:
            raise ValueError(f"Ball {row['id']} changed priority before seeing a usable track")
        if abandoned is not None:
            raise ValueError(f"Ball {row['id']} has decisions after terminal abandonment")
        previous = stamp

        if state == "deferred":
            if active_arm is not None:
                raise ValueError(f"Ball {row['id']} was deferred while already reserved")
            continue
        if state == "assigned":
            if active_arm is not None or first_assignment is not None:
                raise ValueError(f"Ball {row['id']} was assigned twice without a handoff")
            active_arm, active_since = event["arm"], stamp
            first_assignment = stamp
        elif state == "reassigned" or (state == "abandoned" and active_arm is not None):
            trigger = _trigger(rows, event, row)
            if (active_arm is None or event.get("from_arm") != active_arm
                    or trigger["forecast_s"] < active_since - EPS):
                raise ValueError(f"Ball {row['id']} relinquished an incompatible reservation")
            if row["contact_s"] is not None and stamp >= row["contact_s"] - EPS:
                raise ValueError(f"Ball {row['id']} changed carts after contact")
            relinquished.append((active_arm, active_since, stamp))
            if state == "reassigned":
                receiver = event.get("to_arm")
                if receiver == active_arm or event.get("arm") != receiver or receiver is None:
                    raise ValueError(f"Ball {row['id']} did not receive a distinct receiver cart")
                active_arm, active_since = receiver, stamp
            else:
                abandoned = event
                active_arm, active_since = None, None
        elif state == "abandoned":
            if event.get("from_arm") is not None:
                raise ValueError(f"Ball {row['id']} names a cart without an active reservation")
            abandoned = event
        else:
            raise ValueError(f"Unexpected dispatch state {state!r} for ball {row['id']}")
        if active_arm is not None and not 0 <= active_arm < arm_count:
            raise ValueError(f"Ball {row['id']} was sent to an unavailable cart")

    reported_first = row.get("first_assignment_s")
    if (reported_first is not None or relinquished) and not _same_stamp(reported_first, first_assignment):
        raise ValueError(f"Ball {row['id']} has an inconsistent first assignment timestamp")
    if active_arm != row["arm"] or (active_arm is not None and not _same_stamp(active_since, row["assignment_s"])):
        raise ValueError(f"Ball {row['id']} final command does not match the dispatch timeline")
    if abandoned is not None:
        if (not _same_stamp(row.get("abandoned_s"), abandoned["time_s"])
                or not abandoned.get("reason") or row.get("abandoned_reason") != abandoned["reason"]
                or row["reason"] != "abandoned" or row["assignment_s"] is not None or row["plan_s"] is not None):
            raise ValueError(f"Ball {row['id']} retry or plan remained after abandonment")
    elif row.get("abandoned_s") is not None or row.get("abandoned_reason") is not None:
        raise ValueError(f"Ball {row['id']} has no matching abandonment event")

    attempts = row.get("attempts", ())
    if len(attempts) != len(relinquished):
        raise ValueError(f"Ball {row['id']} archived the wrong number of prior reservations")
    for attempt, (arm, start, end) in zip(attempts, relinquished):
        if attempt["arm"] != arm or not _same_stamp(attempt["assignment_s"], start):
            raise ValueError(f"Ball {row['id']} archived an inconsistent prior cart")
        finished = attempt.get("relinquish_s", attempt.get("end_s"))
        if finished is not None and not _same_stamp(finished, end):
            raise ValueError(f"Ball {row['id']} archived a different relinquishment timestamp")
        plan = attempt.get("plan_s")
        if plan is not None and not start - EPS <= plan <= end + EPS:
            raise ValueError(f"Ball {row['id']} had a command outside its reserved interval")
        if attempt.get("contact_s") is not None:
            raise ValueError(f"Ball {row['id']} relinquished a prior attempt that had made contact")


def audit_reassign(episode, result, policy):
    if policy != "reassign":
        audit_dispatch(episode, result, 2, policy)
        return
    audit(episode, result)
    if (result["arm_count"], result["cart_count"], result["policy"]) != (2, 2, policy):
        raise ValueError("The reassign treatment must use two independent carts")
    paths = result["cart_paths_m"]
    if len(paths) != 2 or not np.all(np.isfinite(paths)) or min(paths) < 0.:
        raise ValueError("Both reassign carts must report valid world-frame odometry")
    rows = {row["id"]: row for row in result["shots"]}
    for row in rows.values():
        _audit_events(row, rows, episode.duration_s, result["arm_count"])
    abandoned = Counter(row["abandoned_reason"] for row in rows.values() if row.get("abandoned_s") is not None)
    if dict(abandoned) != result["abandonment"]:
        raise ValueError("Reassign abandonment totals disagree with the audited decision log")


def conflict_pairs(rows):
    contested = {row["group"]: row for row in rows if row["kind"] == "contested"}
    for exclusive in rows:
        first = contested.get(exclusive["group"])
        if first is not None and exclusive["kind"] == "exclusive" and first["launch_s"] < exclusive["launch_s"]:
            yield first, exclusive


def summarize_conflicts(results):
    pairs = [pair for result in results for pair in conflict_pairs(result["shots"])]
    both_options = [(first, second) for first, second in pairs if first.get("both_carts_feasible")]
    exclusive_one = [(first, second) for first, second in pairs if len(second.get("candidate_carts_seen", ())) == 1]
    jointly_observed = [(first, second) for first, second in both_options
                       if len(second.get("candidate_carts_seen", ())) == 1]
    distinct_cart_pairs = [(first, second) for first, second in pairs if first["arm"] is not None
                           and second["arm"] is not None and first["arm"] != second["arm"]]
    return dict(
        designed_pairs=len(pairs), contested_both_carts_feasible=len(both_options),
        exclusive_one_candidate_cart_seen=len(exclusive_one),
        contested_both_and_exclusive_one_seen=len(jointly_observed),
        assigned_to_distinct_carts=len(distinct_cart_pairs),
        contested_qualified=sum(first["qualified"] for first, _ in pairs),
        exclusive_qualified=sum(second["qualified"] for _, second in pairs),
        both_qualified=sum(bool(first["qualified"] and second["qualified"]) for first, second in pairs),
        both_qualified_with_both_cart_contested=sum(bool(first["qualified"] and second["qualified"])
                                                    for first, second in both_options),
    )


def strategic_events(results):
    events = []
    for result in results:
        rows = {row["id"]: row for row in result["shots"]}
        for row in rows.values():
            for event in row.get("decision_log", ()):
                if event["state"] == "reassigned" or (event["state"] == "abandoned" and event.get("from_arm") is not None):
                    trigger = rows[event["trigger_ball_id"]]
                    item = dict(event)
                    item.update(
                        seed=result["seed"], ball_id=row["id"], ball_kind=row["kind"],
                        trigger_kind=trigger["kind"], trigger_assigned_arm=trigger["arm"],
                        trigger_kept_by_released_cart=trigger["arm"] == event["from_arm"],
                        changed_ball_held=row["held"], changed_ball_qualified=row["qualified"],
                        trigger_held=trigger["held"], trigger_qualified=trigger["qualified"],
                    )
                    events.append(item)
    return events


def _archive_violations(attempt):
    return [limit for limit, key, pred in (
        ("acceleration", "peak_accel", lambda x: x > 4.),
        ("speed", "peak_speed", lambda x: x > 1.),
        ("joint_range", "joint_margin_rad", lambda x: x < 0.),
        ("force", "force_fraction", lambda x: x > 1.000001),
        ("inter_arm_contact", "arm_collision", bool),
    ) if attempt.get(key) is not None and pred(attempt[key])]


def treatment_summary(results, duration_s):
    overview = summarize_system(results, duration_s)
    events = strategic_events(results)
    handoffs = [event for event in events if event["state"] == "reassigned"]
    drops = [event for event in events if event["state"] == "abandoned"]
    attempts = [attempt for result in results for row in result["shots"] for attempt in row.get("attempts", ())]
    overview.update(conflicts=summarize_conflicts(results), strategic_events=events, strategy=dict(
        precontact_handoffs=len(handoffs), precontact_drops=len(drops),
        changed_balls_held=len({(event["seed"], event["ball_id"]) for event in handoffs if event["changed_ball_held"]}),
        changed_balls_qualified=len({(event["seed"], event["ball_id"]) for event in handoffs
                                    if event["changed_ball_qualified"]}),
        handoffs_with_both_qualified=sum(bool(event["changed_ball_qualified"] and event["trigger_qualified"])
                                         for event in handoffs),
        handoff_triggers_qualified_by_released_cart=sum(bool(event["trigger_kept_by_released_cart"]
                                                             and event["trigger_qualified"]) for event in handoffs),
        drop_triggers_qualified_by_released_cart=sum(bool(event["trigger_kept_by_released_cart"]
                                                          and event["trigger_qualified"]) for event in drops),
        archived_prior_attempts=len(attempts), prior_attempt_violations=dict(Counter(
            limit for attempt in attempts for limit in _archive_violations(attempt))),
    ))
    return overview


def summarize(episodes):
    durations = np.array([episode["duration_s"] for episode in episodes])
    duration_s = float(durations.sum())
    draws = np.random.default_rng(24691).integers(len(episodes), size=(10000, len(episodes)))
    geometry = coverage(episodes)
    gaps = [end["launch_s"] - start["launch_s"] for e in episodes for start, end in conflict_pairs(e["launcher"])]
    geometry["designed_conflict_pairs"] = len(gaps)
    geometry["conflict_launch_gap_range_s"] = [min(gaps), max(gaps)] if gaps else None
    return dict(
        seeds=[episode["seed"] for episode in episodes], common_duration_s=duration_s, launch_geometry=geometry,
        policies={name: treatment_summary([episode[name] for episode in episodes], duration_s) for name in POLICIES},
        paired={f"{candidate}_vs_{baseline}": compare(episodes, baseline, candidate, durations, draws)
                for baseline, candidate in combinations(POLICIES, 2)},
        episodes=episodes,
    )


def validate(seeds, *, blocks=6, output="two_cart_reassign_validation"):
    episodes = []
    for index, seed in enumerate(seeds):
        episode = make_episode(seed, GRAVITY, PHYSICS_STEP_S, blocks=blocks)
        order = RUN_ORDERS[index % len(RUN_ORDERS)]
        result = dict(seed=seed, duration_s=episode.duration_s, run_order=order,
                      launcher=[asdict(launch) for launch in episode.launches])
        for name in order:
            result[name] = run_two_cart(episode, 2, policy=name)
            audit_reassign(episode, result[name], name)
        episodes.append(result)
        counts = ", ".join(f"{name} {result[name]['qualified']}" for name in POLICIES)
        print(f"Triplet {index + 1}/{len(seeds)}, seed {seed}, {counts}", flush=True)

    report = summarize(episodes)
    filename = output if output.endswith(".json") else f"{output}.json"
    (ROOT / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Qualified catches per minute", {name: data["qualified_per_minute"]
                                          for name, data in report["policies"].items()}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=EVAL_SEEDS)
    parser.add_argument("--blocks", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--output", default="two_cart_reassign_validation", help="JSON filename in the run directory")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique nonnegative integers")
    validate(args.seeds, blocks=args.blocks, output=args.output)
