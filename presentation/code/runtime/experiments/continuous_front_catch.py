"""Catch a ball every three seconds using only delayed camera observations."""
import argparse
import json

import mujoco
import numpy as np

from experiments.front_catch import FRONT, POSTURES, TARGET, VALIDATION_ANGLE
from experiments.intercept_tracking import initial
from experiments.run_paths import ROOT
from experiments.observed_long_arc import capture_center
from experiments.rolling_reach import compare
from experiments.rolling_success import StudyTrack
from scene_setup.scene import build_scene


PERIOD = 3.
RELEASE_AFTER = 1.55
# Horizontal heading of the incoming ball and lateral/vertical interception offsets.
SHOTS = (
    (0., 0., 0.),
    (-26., -.018, 0.),
    (0., .015, -.006),
    (16., .010, 0.),
    (24., .010, .008),
    (-17., -.018, -.004),
    (0., -.004, 0.),
    (12., .010, 0.),
)


class CadenceViolation(ValueError):
    def __init__(self, message, completed):
        super().__init__(message)
        self.completed = completed.copy()


def lane_rotation(heading_deg):
    a = np.deg2rad(heading_deg)
    return np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])


def home_data(model, posture=POSTURES[VALIDATION_ANGLE]):
    data = initial(model)
    joints = [model.joint(f"joint{i}") for i in range(1, 8)]
    ids = [model.actuator(f"act{i}").id for i in range(1, 8)]
    dofs = [j.dofadr[0] for j in joints]
    data.qpos[[j.qposadr[0] for j in joints]] = posture
    data.ctrl[ids] = posture
    mujoco.mj_forward(model, data)
    data.ctrl[ids] += data.qfrc_bias[dofs] / model.actuator_gainprm[ids, 0]
    mujoco.mj_forward(model, data)
    return data


def launch_conditions(model, heading_deg, lateral, height):
    # This geometry belongs to the simulator's launcher. The controller does not use it.
    rotation = lane_rotation(heading_deg)
    duration = .366
    velocity_at_intercept = rotation @ [-1.24, 0., -.64]
    target = TARGET + [0., lateral, height]
    gravity = model.opt.gravity
    # Semi-implicit flight on the configured physics grid.
    p = target - duration * velocity_at_intercept + .5 * gravity * duration * (duration - model.opt.timestep)
    v = velocity_at_intercept - duration * gravity
    return p, v, target, velocity_at_intercept


def run_sequence(count, *, shots=SHOTS, save=True):
    model = build_scene("ball")
    data = home_data(model)
    launches = [(heading, *launch_conditions(model, heading, lateral, height))
                for heading, lateral, height in (shots[i % len(shots)] for i in range(count))]
    return run_observed_sequence(model, data, launches,
        trial_options=dict(horizontal_approach=FRONT, intercept_origin=TARGET, heights=(0.,)),
        release_after=RELEASE_AFTER, output_name="continuous_observed_catch" if save else None)


def run_observed_sequence(model, data, launches, *, trial_options, release_after, output_name=None, planner_type=None,
                          seed=3201, period=PERIOD, carry_previous_ball=False, first_shot=0, capture_frames=None,
                          before_launch=None, integration_sensor=None, integration_wind=None, integration_audit=False):
    launches = tuple(launches)
    end_shot = first_shot + len(launches)
    frames, results = ([] if capture_frames is None else capture_frames), []
    base = trial_options.get("base_controller")
    arm_q = [model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
    arm_v = [model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
    ball = model.joint("flight").qposadr[0]
    active_ball = data.joint("flight")
    previous = data.joint("previous_flight") if carry_previous_ball else None
    hand_geom = {geom for geom, body in enumerate(model.geom_bodyid)
                 if (model.body(body).name or "").startswith("hand/")}
    active_geom = model.geom("projectile").id
    for index, (heading, p, v, target, velocity_at_intercept) in enumerate(launches, start=first_shot):
        start = index * period
        release = start + release_after
        if abs(data.time - start) > 1.e-8:
            raise ValueError("Continuous simulation missed its launch cadence")
        if before_launch is not None:
            before_launch(model, data, index)
        if previous is not None and index:
            if previous.qpos[2] > .065:
                raise CadenceViolation("The inactive ball has not yet arrived at the floor", results)
            previous.qpos[:] = active_ball.qpos
            previous.qvel[:] = active_ball.qvel
            archived_position = previous.qpos.copy()
            archived_velocity = previous.qvel.copy()
            previous_dof = model.joint("previous_flight").dofadr[0]
            active_dof = model.joint("flight").dofadr[0]
            data.qacc_warmstart[previous_dof:previous_dof + 6] = data.qacc_warmstart[active_dof:active_dof + 6]
        q_before, v_before = data.qpos[arm_q].copy(), data.qvel[arm_v].copy()
        palm_start = capture_center(data).copy()
        precontact_travel = 0.
        peak_plan = None
        first_plan_point = None
        final_contact_palm = None
        actual_contact_ball = None
        floor_before_next = False
        forecast_s = first_observation_s = last_observation_s = None
        first_prediction_frames = 0
        preplan_drift = 0.
        base_start = None if base is None else data.qpos[base.qadr].copy()
        base_travel = base_peak_speed = 0.
        base_at_contact = None
        first_frame = True
        previous_ball_z = actual_crossing_s = actual_crossing_offset_m = None

        def sensor(*args, **kwargs):
            camera = (integration_sensor or StudyTrack)(*args, **kwargs)
            camera.min_frames = 4
            camera.noise_m = .001
            return camera

        def record(m, state, info, sensor, tracker):
            nonlocal precontact_travel, peak_plan, first_plan_point, final_contact_palm, floor_before_next, first_frame
            nonlocal actual_contact_ball
            nonlocal release
            nonlocal forecast_s, first_observation_s, last_observation_s, first_prediction_frames, preplan_drift
            nonlocal base_travel, base_peak_speed, base_at_contact
            nonlocal previous_ball_z, actual_crossing_s, actual_crossing_offset_m
            if integration_wind is not None:
                integration_wind(m, state, info, index, start, p, v, target)
            if first_frame:
                if not (np.array_equal(state.qpos[arm_q], q_before) and np.array_equal(state.qvel[arm_v], v_before)):
                    raise ValueError("Launch altered the arm state")
                if previous is not None and index:
                    if not (np.array_equal(previous.qpos, archived_position)
                            and np.array_equal(previous.qvel, archived_velocity)):
                        raise ValueError("The previous ball's state changed at the next launch")
                first_frame = False
            time = float(state.time)
            if integration_audit:
                z = float(state.joint('flight').qpos[2])
                level = float(trial_options['intercept_origin'][2])
                ball_xy = state.joint('flight').qpos[:2].copy()
                cart_xy = np.zeros(2) if base is None else state.qpos[base.qadr].copy()
                if actual_crossing_s is None and previous_ball_z is not None and previous_ball_z[1] > level >= z:
                    old_t, old_z, old_ball, old_cart = previous_ball_z
                    fraction = (old_z-level)/(old_z-z)
                    actual_crossing_s = old_t + (time-old_t)*fraction
                    crossing_ball = old_ball + fraction*(ball_xy-old_ball)
                    crossing_cart = old_cart + fraction*(cart_xy-old_cart)
                    actual_crossing_offset_m = float(np.linalg.norm(
                        crossing_ball - (trial_options['intercept_origin'][:2]+crossing_cart)))
                previous_ball_z = (time, z, ball_xy, cart_xy)
            if info.get("release_s") is not None:
                release = info["release_s"]
            palm = capture_center(state).copy()
            contact = info["first_contact_s"]
            if base is not None:
                base_peak_speed = max(base_peak_speed, float(np.linalg.norm(state.qvel[base.dofs])))
                if contact is None:
                    base_travel = max(base_travel, float(np.linalg.norm(state.qpos[base.qadr] - base_start)))
                elif base_at_contact is None:
                    base_at_contact = state.qpos[base.qadr].tolist()
            if contact is None and time <= release:
                precontact_travel = max(precontact_travel, float(np.linalg.norm(palm - palm_start)))
            elif contact is not None and final_contact_palm is None:
                final_contact_palm = palm
                actual_contact_ball = state.qpos[ball:ball + 3].tolist()
            plan = info.get("applied_reference")
            plan_point = None if plan is None else getattr(plan, "forecast_point", plan.point)
            if plan is not None and contact is None:
                if first_plan_point is None:
                    first_plan_point = plan_point.copy()
                peak_plan = plan_point.copy()
            if time >= release and info["floor"]:
                floor_before_next = True
            estimate = sensor.estimate
            application = info.get("first_application_s")
            if application is None or time <= application + 1.e-9:
                preplan_drift = max(preplan_drift, float(np.linalg.norm(palm - palm_start)))
            if forecast_s is None and estimate is not None:
                forecast_s = estimate.time
                first_prediction_frames = len(sensor.frames)
                first_observation_s, last_observation_s = sensor.frames[0][0], sensor.frames[-1][0]
                if not (start - 1.e-9 <= first_observation_s < last_observation_s
                        and last_observation_s + sensor.latency_s <= forecast_s + 1.e-9):
                    raise ValueError("First prediction used a frame before launch or before delivery")
            forecast = np.full((3, 3), np.nan)
            observed = np.full((4, 3), np.nan)
            if contact is None and time < release and not info["floor"]:
                for i, (_, point) in enumerate(list(sensor.frames)[-len(observed):]):
                    observed[i] = point
                if estimate is not None:
                    forecast[:] = [estimate.at(time + k)[0] for k in (.035, .085, .135)]
            row = (time, index, state.qpos.copy(), palm,
                   np.full(3, np.nan) if plan_point is None or contact is not None else plan_point.copy(), forecast, observed)
            if base is not None:
                row += (np.full(2, np.nan) if base.goal is None else base.goal.copy(),)
            if frames and abs(frames[-1][0] - time) < 1.e-9:
                frames[-1] = row
            else:
                frames.append(row)

        result = compare(model, seed, index, p, v, "normal", "track_reserve", False,
                         sensor_type=sensor, record_frame=record, planner_type=planner_type,
                         trial_options=dict(trial_options, continuous_state=(data, start + period),
                                            release_after=release_after))
        plan_s = result["first_application_s"]
        if plan_s is not None and (forecast_s is None or plan_s < forecast_s - 1.e-9):
            raise ValueError("An interception plan was applied before a delivered camera prediction")
        separation = active_ball.qpos[:3] - capture_center(data)
        hand_contact = any(active_geom in (c.geom1, c.geom2) and (c.geom1 in hand_geom or c.geom2 in hand_geom)
                           for c in data.contact)
        detached = not hand_contact and (np.linalg.norm(separation) > .14
                                        or (separation[2] < -.075 and active_ball.qvel[2] < -.20))
        velocity = result["precontact_ball_velocity"]
        speed_xy = elevation = incoming_direction = None
        if velocity is not None:
            speed_xy = float(np.linalg.norm(velocity[:2]))
            elevation = float(np.rad2deg(np.arctan2(velocity[2], speed_xy)))
            incoming_direction = "rising" if velocity[2] > .10 else "horizontal" if abs(elevation) <= 12. else "descending"
        results.append(dict(
            shot=index + 1, launch_s=start, release_s=release, heading_deg=heading, launch=p.tolist(),
            palm_at_launch=palm_start.tolist(),
            arm_q_at_launch=q_before.tolist(), arm_peak_speed_at_launch_rad_s=float(np.max(np.abs(v_before))),
            forecast_s=forecast_s, plan_s=plan_s, first_observation_s=first_observation_s,
            last_observation_s=last_observation_s, first_prediction_frames=first_prediction_frames,
            preplan_drift_m=preplan_drift,
            designed_point=target.tolist(), first_planned_point=None if first_plan_point is None else first_plan_point.tolist(),
            planned_point=None if peak_plan is None else peak_plan.tolist(),
            inbound_at_plane=velocity_at_intercept.tolist(), contact_s=result["first_contact_s"],
            close_s=result["close_s"], peak_contact20_rad_s2=result.get("peak_contact20_accel"),
            actual_contact_palm=None if final_contact_palm is None else final_contact_palm.tolist(),
            actual_contact_ball=actual_contact_ball,
            precontact_ball_velocity=velocity, precontact_horizontal_speed_m_s=speed_xy,
            precontact_elevation_deg=elevation, incoming_direction=incoming_direction,
            precontact_movement_m=precontact_travel, held=result["held"], qualified=result["qualified"],
            peak_accel=result["peak_accel"], peak_speed=result["peak_speed"], margin=result["joint_margin_rad"],
            force_fraction=result["force_fraction"], plans=result["plans_applied"],
            floor_before_next=floor_before_next, detached_before_next=bool(detached), qp_overruns=result["qp_overruns"],
            arm_deadline_misses=result.get("deadline_misses"),
            missed_first_contact_command=result.get("onset_deadline_missed"),
        ))
        if base is not None:
            if base.move_s is not None and (forecast_s is None or base.move_s < forecast_s - 1.e-9):
                raise ValueError("The base moved before a delivered camera prediction")
            results[-1].update(base_move_s=base.move_s, base_at_launch=base_start.tolist(),
                               base_at_contact=base_at_contact, base_travel_m=base_travel,
                               base_peak_speed_m_s=base_peak_speed,
                               intercept_height_m=getattr(base, "intercept_height", None),
                               observed_intercept_mode=getattr(base, "mode", None))
            if hasattr(base, 'request_log'):
                results[-1]['base_requests'] = base.request_log
            if hasattr(base, 'guard_events'):
                results[-1]['base_guard_events'] = base.guard_events
                results[-1]['base_guard_samples'] = base.guard_samples
        if integration_audit:
            results[-1]['actual_crossing_s'] = actual_crossing_s
            results[-1]['actual_crossing_offset_m'] = actual_crossing_offset_m
            results[-1]['solver_times'] = result.get('solver_times', [])
            if getattr(base, "retention_preshape_angle", None) is not None:
                results[-1]["retention_preshape_angle_rad"] = base.retention_preshape_angle
        if carry_previous_ball:
            results[-1].update(hand_contact_at_interval_end=hand_contact,
                               ball_palm_offset_at_interval_end=separation.tolist(),
                               ball_velocity_at_interval_end=active_ball.qvel[:3].tolist())
        results[-1].update(result.get("release_tip", {}))
        results[-1].update(result.get("release_reset", {}))
        if "tactile_fallback" in result:
            results[-1].update(tactile_fallback=result["tactile_fallback"],
                               active_mpc_held=result["active_mpc_held"],
                               active_mpc_qualified=result["active_mpc_qualified"])
        if "physical_hold" in result:
            results[-1]["physical_hold_without_admission_gate"] = bool(result["physical_hold"])
        if "visual_brake" in result:
            results[-1]["visual_brake"] = result["visual_brake"]
        print(json.dumps(results[-1]), flush=True)
        if index + 1 < end_shot and not floor_before_next and active_ball.qpos[2] > .08:
            if not (carry_previous_ball and detached):
                raise CadenceViolation(f"Ball {index + 1} did not leave the hand before the next launch", results)
    times, indices, poses, palms, plans, forecasts, observations, *base_goals = zip(*frames)
    values = np.asarray(times)
    if not np.allclose(np.diff(values), model.opt.timestep, rtol=0., atol=1.e-8):
        raise ValueError("Trace lost physics-frame continuity")
    count = len(results)
    summary = dict(period_s=period, duration_s=end_shot * period, previous_ball=carry_previous_ball,
                   shots=count, held=sum(r["held"] for r in results),
                   qualified=sum(r["qualified"] for r in results), results=results,
                   hold_definition="stable contact from 0.30 s after touch until planned release; at least 0.45 s")
    if output_name is not None:
        base_trace = {} if base is None else dict(base=np.asarray(poses)[:, base.qadr], base_goal=base_goals[0])
        np.savez_compressed(ROOT / f"{output_name}_trace.npz", time=values, shot=indices, qpos=poses,
                            palm=palms, plan=plans, forecast=forecasts, observed=observations, **base_trace)
        (ROOT / f"{output_name}_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{summary['held']}/{count} retained until release; {summary['qualified']}/{count} seven-axis qualified.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=len(SHOTS))
    args = parser.parse_args()
    if args.count < 2:
        parser.error("A continuous demonstration requires at least two launches")
    run_sequence(args.count)
