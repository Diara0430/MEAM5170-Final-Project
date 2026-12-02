"""Learn a bounded velocity-matching choice from matched cuboid catches."""
import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from controllers.palm_aim import PalmAimRecovery
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.rolling_reach import compare
from experiments.shape_catch import BoxObserver, box_launch
from experiments.wrist_benefit_analysis import PROFILES
from scene_setup.scene import build_scene


ROOT = Path("runs")
FIT = ROOT / "learned_velocity_fit.json"
BASELINE = .30
LOWER = .15
DEVELOPMENT = range(2201, 2209)
VALIDATION = range(2221, 2229)
REPLICATION = {"rep_a": range(2241, 2257), "rep_b": range(2271, 2287)}
REPLICATION_FIT_SHA256 = "973a6ff1c15f122e27a00bdc8d2b1d5fd11fde16188e2901443f502d7ceca5cf"
FEATURES = ("normal_arrival_speed_m_s", "lateral_miss_m")


class VelocityMatch(PalmAimRecovery):
    """Pick one fraction per throw. The existing MPC plans and tracks the arm."""

    def __init__(self, model, data, *args, fraction, fit, **kwargs):
        super().__init__(model, data, *args, **kwargs)
        self.home = capture_center(data)
        self.fraction = fraction
        self.fit = fit
        self.features = None

    def solve(self, data, p, v, now, previous, durations=None):
        estimate = self.observer.estimate
        if self.features is None and estimate is not None and now <= .45:
            crossing = estimate.descending_crossing(self.home[2])
            if crossing is not None and .24 <= crossing - now <= 1.20:
                point, velocity = estimate.at(crossing)
                normal = self.orientation[:, 2]
                offset = point - self.home
                lateral = offset - (offset @ normal) * normal
                self.features = [float(velocity @ normal), float(np.linalg.norm(lateral))]
                self.fraction = self.choose_fraction(self.features)
        self.approach = replace(self.approach, fraction=self.fraction)
        return super().solve(data, p, v, now, previous, durations=durations)

    def choose_fraction(self, features):
        return self.fraction if self.fit is None else select_fraction(features, self.fit)


def select_fraction(features, fit):
    z = (np.asarray(features) - fit["mean"]) / fit["scale"]
    score = np.r_[1., z] @ fit["coefficients"]
    return LOWER if score > 0. else BASELINE


def frozen_fit(replication=False):
    raw = FIT.read_bytes()
    if replication and hashlib.sha256(raw).hexdigest() != REPLICATION_FIT_SHA256:
        raise ValueError("Replication requires the exact fit from the first experiment")
    return json.loads(raw)


def batch(group, seeds):
    model = build_scene("box")
    center = capture_center(initial(model))
    fit = frozen_fit(group in REPLICATION) if group != "dev" else None
    arms = ("baseline", "lower", "learned") if fit is not None else ("baseline", "lower")
    for seed in seeds:
        out = ROOT / f"learned_velocity_{group}_{seed}.csv"
        if out.exists():
            continue
        partial = out.with_suffix(".partial")
        with partial.open("x", newline="", encoding="utf-8") as stream:
            writer = None
            for case, p, v, *_ in throws(center, model.opt.gravity, seed):
                profile = PROFILES[(seed + case) % len(PROFILES)]
                shift = (seed + case) % len(arms)
                for mode in arms[shift:] + arms[:shift]:
                    planners = []

                    def make(*args, **kwargs):
                        planner = VelocityMatch(*args, fraction=LOWER if mode == "lower" else BASELINE,
                                                fit=fit if mode == "learned" else None, **kwargs)
                        planners.append(planner)
                        return planner

                    def sensor(*args, **kwargs):
                        return BoxObserver(*args, use_pose=True, **kwargs)

                    result = compare(model, seed, case, p, v, profile, "track_reserve", True,
                                     sensor_type=sensor, planner_type=make,
                                     trial_options={"launch_rotation": box_launch(seed, case)})
                    planner = planners[0]
                    row = dict(seed=seed, case=case, profile=profile, mode=mode,
                               features=json.dumps(planner.features), fraction=planner.fraction,
                               held=result["held"], qualified=result["qualified"],
                               peak_accel=result["peak_accel"],
                               peak_speed=result["peak_speed"], joint_margin_rad=result["joint_margin_rad"],
                               force_fraction=result["force_fraction"], plans_applied=result["plans_applied"],
                               last_target_fraction=result["last_target_fraction"],
                               near_overruns=result["near_overruns"], near_steps=result["near_steps"],
                               peak_contact20_accel=result["peak_contact20_accel"])
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
        partial.rename(out)
        print(out, flush=True)


def paired(group, seeds, arms):
    trials = []
    for seed in seeds:
        cases = {}
        with (ROOT / f"learned_velocity_{group}_{seed}.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                case, mode = int(row["case"]), row["mode"]
                pair = cases.setdefault(case, {})
                profile = PROFILES[(seed + case) % len(PROFILES)]
                if int(row["seed"]) != seed or row["profile"] != profile or mode in pair:
                    raise ValueError("Duplicate or misplaced rollout")
                pair[mode] = row
        if set(cases) != set(range(8)) or any(set(pair) != set(arms) for pair in cases.values()):
            raise ValueError("Missing paired rollout")
        for case in range(8):
            pair = cases[case]
            if len({row["features"] for row in pair.values()}) != 1:
                raise ValueError("Decision features changed between controller arms")
            trials.append(pair)
    return trials


def train():
    pairs = paired("dev", DEVELOPMENT, ("baseline", "lower"))
    inputs, outcomes = [], []
    for pair in pairs:
        features = json.loads(pair["baseline"]["features"])
        if features is not None:
            inputs.append(features)
            outcomes.append(int(pair["lower"]["qualified"]) - int(pair["baseline"]["qualified"]))
    x = np.array(inputs)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-9] = 1.
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    weights = np.linalg.solve(design.T @ design + np.diag([0., 8., 8.]), design.T @ outcomes)
    fit = dict(features=FEATURES, mean=mean.tolist(), scale=scale.tolist(),
               coefficients=weights.tolist(), observed=len(x), seeds=list(DEVELOPMENT),
               paired_lower_gains=outcomes.count(1), paired_lower_losses=outcomes.count(-1))
    temporary = FIT.with_suffix(".partial")
    temporary.write_text(json.dumps(fit, indent=2) + "\n")
    temporary.replace(FIT)
    print(json.dumps(fit), flush=True)


def score_pairs(pairs, seeds, fit):
    arms = ("baseline", "lower", "learned")
    summary = {"throws": len(pairs), "validation_seeds": list(seeds)}
    for pair in pairs:
        row = pair["learned"]
        features = json.loads(row["features"])
        expected = BASELINE if features is None else select_fraction(features, fit)
        for arm, fraction in zip(arms, (BASELINE, LOWER, expected)):
            row = pair[arm]
            if float(row["fraction"]) != fraction:
                raise ValueError("Recorded choice disagrees with the frozen rule")
            if "peak_speed" in row:
                qualified = (int(row["held"]) and float(row["peak_accel"]) <= 4.
                             and float(row["peak_speed"]) <= 1. and float(row["joint_margin_rad"]) >= 0.
                             and float(row["force_fraction"]) <= 1.000001)
                if bool(qualified) != bool(int(row["qualified"])):
                    raise ValueError("Inconsistent seven-axis qualification")
    for arm in arms:
        rows = [pair[arm] for pair in pairs]
        contact_peaks = [float(r["peak_contact20_accel"]) for r in rows if r["peak_contact20_accel"]]
        held_accel_exceeded = sum(int(r["held"]) and float(r["peak_accel"]) > 4. for r in rows)
        summary[arm] = dict(
            held=sum(int(r["held"]) for r in rows),
            qualified=sum(int(r["qualified"]) for r in rows),
            lower_selected=sum(float(r["fraction"]) == LOWER for r in rows),
            contact_peaks=len(contact_peaks),
            median_contact20_accel=float(np.median(contact_peaks)) if contact_peaks else None,
            held_accel_exceeded=held_accel_exceeded,
        )
        if "near_steps" in rows[0]:
            summary[arm].update(
                near_steps=sum(int(r["near_steps"]) for r in rows),
                near_overruns=sum(int(r["near_overruns"]) for r in rows),
                no_applied_plan=sum(not int(r["plans_applied"]) for r in rows),
                applied_lower=sum(bool(r["last_target_fraction"]) and float(r["last_target_fraction"]) == LOWER
                                  for r in rows),
            )
    summary["same_fraction_qualification_disagreements"] = sum(
        pair["learned"]["qualified"]
        != pair["lower" if float(pair["learned"]["fraction"]) == LOWER else "baseline"]["qualified"]
        for pair in pairs
    )
    for strategy, control in (("learned", "baseline"), ("learned", "lower"), ("lower", "baseline")):
        diff = np.array([int(p[strategy]["qualified"]) - int(p[control]["qualified"]) for p in pairs])
        seed_means = diff.reshape(len(seeds), 8).mean(axis=1)
        rng = np.random.default_rng(517)
        bootstrap = rng.choice(seed_means, (10000, len(seed_means))).mean(axis=1)
        summary[f"{strategy}_vs_{control}"] = dict(gains=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                                                   ci95_pp=np.percentile(100 * bootstrap, [2.5, 97.5]).tolist())
    return summary


def summarize(replication=False):
    arms = ("baseline", "lower", "learned")
    fit = frozen_fit(replication)
    if replication:
        batches = {group: paired(group, seeds, arms) for group, seeds in REPLICATION.items()}
        summary = {group: score_pairs(pairs, REPLICATION[group], fit) for group, pairs in batches.items()}
        all_pairs = [pair for pairs in batches.values() for pair in pairs]
        seeds = [seed for group in REPLICATION.values() for seed in group]
        summary["pooled"] = score_pairs(all_pairs, seeds, fit)
        summary["fit_sha256"] = REPLICATION_FIT_SHA256
    else:
        summary = score_pairs(paired("validate", VALIDATION, arms), VALIDATION, fit)
    name = "learned_velocity_replication.json" if replication else "learned_velocity_summary.json"
    (ROOT / name).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    partitions = {"dev": DEVELOPMENT, "validate": VALIDATION, **REPLICATION}
    parser.add_argument("stage", choices=(*partitions, "train", "summary", "rep_summary"))
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    if args.stage in partitions:
        expected = partitions[args.stage]
        if not set(args.seeds) <= set(expected):
            parser.error("seeds must be within the frozen partition")
        batch(args.stage, args.seeds or expected)
    elif args.stage == "train":
        train()
    else:
        summarize(replication=args.stage == "rep_summary")
