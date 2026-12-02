"""Compare a camera-gated stronger finger preshape on new frontal catches."""
import argparse
from dataclasses import replace
from functools import partial
import json

import mujoco
import numpy as np

from controllers.sphere_cage import SphereCageClosure
from experiments.continuous_front_catch import CadenceViolation, run_observed_sequence
from experiments.integrated_observed_catch import PERIOD
from experiments.learned_velocity_match import ROOT
from experiments.mixed_mobile_observed_catch import prepare_sequence, short_launch
from experiments.observed_long_arc import capture_center
from experiments.speed_range_catch import SPEED_GROUPS
from experiments.wide_observed_catch import launch_conditions


GATE_M_S = 2.15
PRESHAPE_RAD = .46
GROUPS = SPEED_GROUPS[1:]


class FastPreshape(SphereCageClosure):
    """Increase the three finger middle-joint preshapes for observed fast frontal flight."""

    minimum_speed_m_s = GATE_M_S

    def __init__(self, model, hand, *, base):
        super().__init__(model, hand)
        self.base = base
        self.gate_decided = False

    def prepare(self, model, data, now, nominal):
        if not self.gate_decided and self.base.observed_horizontal_speed is not None:
            self.gate_decided = True
            if self.base.mode == "front" and self.base.observed_horizontal_speed >= self.minimum_speed_m_s:
                self.config = replace(self.config, preshape_angle=PRESHAPE_RAD)
                self.base.retention_preshape_angle = PRESHAPE_RAD
        super().prepare(model, data, now, nominal)


class MobileCaptureTrace(FastPreshape):
    """Record formation of opposed support using the closure's existing tactile signals."""

    def __init__(self, model, hand, *, base, speed_gate):
        super().__init__(model, hand, base=base)
        self.minimum_speed_m_s = speed_gate
        self.observed_speed = None
        self.touch = self.first_opposition_s = self.first_loaded_groups = self.preshape_at_touch = None
        self.opposed_steps = 0

    def prepare(self, model, data, now, nominal):
        if self.observed_speed is None:
            self.observed_speed = self.base.observed_horizontal_speed
        super().prepare(model, data, now, nominal)

    def observe(self, model, data, velocity=None):
        super().observe(model, data, velocity=velocity)
        stamp = float(data.time)
        if self.touch is None:
            self.touch = stamp
            self.first_loaded_groups = sorted(self.support.loaded)
            self.preshape_at_touch = data.qpos[self.qadr[:3]].tolist()
        elapsed = stamp - self.touch
        if elapsed <= .30 + 1.e-9 and self.support.holding:
            self.opposed_steps += 1
            if self.first_opposition_s is None:
                self.first_opposition_s = elapsed

    def summary(self):
        return dict(observed_horizontal_speed_m_s=self.observed_speed,
                    first_opposition_after_touch_s=self.first_opposition_s,
                    opposed_steps_first_300ms=self.opposed_steps,
                    first_loaded_groups=self.first_loaded_groups,
                    middle_joint_rad_at_first_touch=self.preshape_at_touch)


def run(model, data, options, planner, shots, *, variant, seed, output_name=None, first_shot=0):
    options = dict(options)
    center = options["intercept_origin"]
    if variant:
        options["hand_controller_factory"] = partial(FastPreshape, base=options["base_controller"])
    launches = [short_launch(model, shot) if kind == "short" else launch_conditions(model, center, shot)
                for kind, shot in shots]
    return run_observed_sequence(model, data, launches, trial_options=options, release_after=1.88,
        output_name=output_name, planner_type=planner, seed=seed, period=PERIOD, carry_previous_ball=True,
        first_shot=first_shot)


def new_episode(model, previous_state):
    """Clone the same reconstructed physical start for both policies."""
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, previous_state)
    return data


def inherited_state(stamp, timeline, poses):
    model, data, options, planner = prepare_sequence()
    frame = int(np.argmin(np.abs(timeline - stamp)))
    if frame < 1 or abs(timeline[frame] - stamp) > 1e-8:
        raise ValueError("Missing inherited state at the requested launch boundary")
    data.qpos[:] = poses[frame]
    prior = poses[frame-1].copy()
    active = model.joint("flight").qposadr[0]
    passive = model.joint("previous_flight").qposadr[0]
    # At the boundary the outgoing sphere is transported to the passive body's
    # slot. Use its old slot for the velocity difference across the same step.
    prior[passive:passive+7] = prior[active:active+7]
    prior[active:active+7] = data.qpos[active:active+7]
    mujoco.mj_differentiatePos(model, data.qvel, model.opt.timestep, prior, data.qpos)
    mujoco.mj_forward(model, data)
    data.ctrl[:] = data.actuator_length
    ids = [model.actuator(f"act{i}").id for i in range(1, 8)]
    joints = model.actuator_trnid[ids, 0]
    dofs = model.jnt_dofadr[joints]
    data.ctrl[ids] += data.qfrc_bias[dofs] / model.actuator_gainprm[ids, 0]
    mujoco.mj_forward(model, data)
    return model, data, options, planner


def new_pair(seed, band, anchor, position, reverse, *, speed_limits=None):
    rng = np.random.default_rng(seed)
    conditions = ("rising", "horizontal") if reverse else ("horizontal", "rising")
    result = []
    for condition in conditions:
        rising = condition == "rising"
        heading = -5. + rng.uniform(-2.8, 2.8)
        duration = np.rint((.282 + rng.uniform(-.010, .010)) / .002) * .002
        speed = rng.uniform(*(GROUPS[band] if speed_limits is None else speed_limits))
        vz = 9.81 * .068 / speed + (rng.uniform(.20, .36) if rising else rng.uniform(-.035, .040))
        z_offset = ((.033 if rising else .015) if position == 0 else (-.014 if rising else -.028))
        point = anchor + [.008, .006, z_offset] + rng.uniform(-1., 1., 3) * [.009, .009, .009]
        result.append((condition, ("short", (heading, duration, speed, vz, point.tolist()))))
    return result


def summarize(rows):
    launched = [row for _, row in rows if row is not None]
    touched = [row for row in launched if row["contact_s"] is not None]
    by_direction = {}
    for direction in ("horizontal", "rising", "descending"):
        same = [row for row in touched if row["incoming_direction"] == direction]
        by_direction[direction] = dict(touched=len(same), qualified=sum(row["qualified"] for row in same))
    return dict(
        scheduled=len(rows), launched=len(launched), touched=len(touched), held=sum(row["held"] for row in launched),
        qualified=sum(row["qualified"] for row in launched),
        preshape_activated=sum("retention_preshape_angle_rad" in row for row in launched),
        qualified_in_requested_direction=sum(row is not None and row["qualified"] and row["incoming_direction"] == kind
                                             for kind, row in rows), actual_directions=by_direction)


def validate():
    stamps = (17.5, 20.)
    with np.load(ROOT / "speed_range_catch_trace.npz") as trace:
        timeline, poses = trace["time"], trace["qpos"]
    states = [inherited_state(stamp, timeline, poses) for stamp in stamps]
    sequences = []
    for band in range(len(GROUPS)):
        for repeat in range(8):
            seed = 4031 + 8*band + repeat
            position = repeat % len(states)
            model, snapshot, options, planner = states[position]
            pair = new_pair(seed, band, capture_center(snapshot), position, reverse=(repeat//2) % 2 == 1)
            for variant in ((False, True) if repeat % 2 == 0 else (True, False)):
                failure = None
                try:
                    rows = run(model, new_episode(model, snapshot), options, planner,
                               [shot for _, shot in pair], variant=variant, seed=seed)["results"]
                except CadenceViolation as error:
                    rows, failure = error.completed, str(error)
                sequences.append(dict(seed=seed, band=band, position=position, variant=variant, launcher=pair,
                                      results=rows, cadence_violation=failure))
            print(f"Pair {seed} completed", flush=True)

    def collect(cases, variant):
        rows = []
        for sequence in cases:
            if sequence["variant"] == variant:
                for i, (kind, _) in enumerate(sequence["launcher"]):
                    rows.append((kind, sequence["results"][i] if i < len(sequence["results"]) else None))
        return rows

    def compare(cases):
        return {name: summarize(collect(cases, variant)) for name, variant in (("original", False), ("preshape", True))}

    totals = compare(sequences)
    groups = [dict(horizontal_speed_m_s=limits, **compare([seq for seq in sequences if seq["band"] == band]))
              for band, limits in enumerate(GROUPS)]
    report = dict(period_s=PERIOD, gate_m_s=GATE_M_S, preshape_rad=PRESHAPE_RAD,
                  initial_pose_trace="speed_range_catch_trace.npz", initial_pose_times_s=stamps,
                  totals=totals, groups=groups, sequences=sequences)
    (ROOT / "fast_retention_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(totals=totals, groups=groups)), flush=True)


def record_demo():
    """Continue the archived mobile lead-in from its recorded robot and ball state."""
    validation = json.loads((ROOT / "fast_retention_validation.json").read_text(encoding="utf-8"))
    lead_in = json.loads((ROOT / "speed_range_catch_results.json").read_text(encoding="utf-8"))
    with np.load(ROOT / "speed_range_catch_trace.npz") as archive:
        prefix = {key: archive[key] for key in archive.files}
    boundary = 20.
    previous_count = round(boundary / PERIOD)
    model, snapshot, options, planner = inherited_state(boundary, prefix["time"], prefix["qpos"])
    candidates = [seq for seq in validation["sequences"] if seq["variant"] and seq["band"] == 2
                  and seq["position"] == 1 and all(row["qualified"] for row in seq["results"])
                  and {row["incoming_direction"] for row in seq["results"]} == {"horizontal", "rising"}]
    for seq in candidates:
        result = run(model, new_episode(model, snapshot), options, planner, [shot for _, shot in seq["launcher"]],
                     variant=True, seed=seq["seed"], output_name="fast_retention_demo_suffix")
        if result["qualified"] == 2 and {r["incoming_direction"] for r in result["results"]} == {"horizontal", "rising"}:
            break
    else:
        raise ValueError("No selected replay reproduced both qualified catches")

    stamps = ("launch_s", "release_s", "forecast_s", "plan_s", "first_observation_s", "last_observation_s",
              "contact_s", "close_s", "base_move_s")
    for row in result["results"]:
        row["shot"] += previous_count
        for key in stamps:
            if row.get(key) is not None:
                row[key] += boundary
    result["results"][:0] = lead_in["results"][:previous_count]
    result.update(shots=len(result["results"]), duration_s=boundary + result["duration_s"],
                  held=sum(row["held"] for row in result["results"]),
                  qualified=sum(row["qualified"] for row in result["results"]),
                  lead_in_replay_s=boundary, final_pair_seed=seq["seed"])
    keep = prefix["time"] < boundary - 1e-8
    with np.load(ROOT / "fast_retention_demo_suffix_trace.npz") as suffix:
        joined = {key: np.concatenate((values[keep], suffix[key] + boundary if key == "time"
                                       else suffix[key] + previous_count if key == "shot" else suffix[key]))
                  for key, values in prefix.items()}
    np.savez_compressed(ROOT / "fast_retention_catch_trace.npz", **joined)
    (ROOT / "fast_retention_catch_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Selected demo: {result['held']}/{result['shots']} held, {result['qualified']} seven-axis qualified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="compare over 48 new launches per policy")
    if parser.parse_args().validate:
        validate()
    else:
        record_demo()
