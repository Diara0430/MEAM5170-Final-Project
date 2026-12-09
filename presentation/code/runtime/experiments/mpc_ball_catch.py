"""真实球体的滚动时域接取对照。20ms求解/通信等待期间继续执行旧参考。

固定掌面预测闭指、固定掌面接触闭指、MPC零速度目标、MPC部分速度匹配。
种子800为历史基准，801为本轮独立验证；接触后限幅制动并保持两秒。
"""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
import time

import mujoco
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from controllers.ball_observer import crossing_durations
from controllers import timing
from controllers.arm_reference_tracker import ArmReferenceTracker
from controllers.catching_mpc import CatchingMPC,AccelerationReference,braking_reference
from controllers.catch_approach import EntryTrigger
from controllers.follow_through import StopReference
from controllers.hand import LeapHand
from experiments.active_ball_catch import launch,hold_plan
from experiments.contact_impulse import write_rows
from experiments.intercept_candidates import scenarios
from experiments.intercept_tracking import initial
from experiments.static_grasp import contacts_with
from scene_setup.scene import build_scene


def catch_scores(physically_held, admitted, peak_speed, peak_accel, margin, force_fraction):
    held = admitted and physically_held
    qualified = held and peak_speed <= 1. and peak_accel <= 4. and margin >= 0. and force_fraction <= 1.000001
    return held, qualified


def run_case(model,p,v,scenario,kind,seed,mode,step_observer=None,solver_schedule=None,
             buffer_factory=None,closure_duration=.14,frame_observer=None,hand_controller_factory=None,
             allow_schedule_extension=False,tracker_factory=None,mpc_acceleration_limit=4.,follow_through=None,approach=None,
             observer=None, height_offsets=(0.,), velocity_selection=None, planner_factory=CatchingMPC,
             launch_rotation=None, pre_step_observer=None, initial_arm_q=None, horizontal_approach=None,
             continuous_state=None, release_after=None, intercept_origin=None, release_motion=None,
             base_controller=None, release_dwell=None, release_motion_delay=.16, release_reset=None,
             early_release_motion=None, arm_acceleration_observer=None, observed_tactile_fallback=None,
             visual_brake_factory=None, contact_detection_delay=0., post_contact_object='truth'):
    if not 0. <= contact_detection_delay <= .1 or post_contact_object not in ('truth', 'predictive'):
        raise ValueError('Invalid delayed contact configuration')
    predictive = post_contact_object == 'predictive'
    if predictive and observer is None:
        raise ValueError('Predictive contact requires the flight observer')
    if not np.isfinite(closure_duration) or closure_duration<=0:
        raise ValueError("Closure duration must be positive")
    if buffer_factory is not None and follow_through is not None:
        raise ValueError("Choose one post-contact reference generator")
    if approach is not None and mode != "mpc_match":
        raise ValueError("Approach policies require active velocity-matched MPC")
    if observer is not None and (mode == "static_predict" or (approach and approach.entry)):
        raise ValueError("Observed trials use tactile closure")
    sequence = continuous_state is not None
    if observed_tactile_fallback is not None and (not sequence or observer is None or mode != 'mpc_match'):
        raise ValueError('Tactile fallback requires a continuous observation-gated MPC trial')
    if visual_brake_factory is not None and (observer is None or mode != 'mpc_match' or follow_through is None):
        raise ValueError('Visual braking requires observation-gated velocity matching and bounded follow-through')
    if early_release_motion is not None:
        early_delay, early_callback = early_release_motion
        if (not sequence or release_motion is None or not callable(early_callback)
                or not 0. <= early_delay < release_motion_delay):
            raise ValueError("An early release check requires a later fallback in the continuous sequence")
    if base_controller is not None and not sequence:
        raise ValueError("The moving base requires a continuous observed trial")
    if release_reset is not None:
        fixed_ready = sequence and observer is not None and getattr(release_reset, "allows_fixed_base", False)
        if base_controller is None and not fixed_ready:
            raise ValueError("Release reset requires a compatible observed continuous trial")
        release_reset.begin()
    if sequence:
        data, sequence_end = continuous_state
        if observer is None or initial_arm_q is not None or release_after is None or not (
            0. < release_after < sequence_end - data.time
        ):
            raise ValueError("Continuous catches require observed flight, a release, and an inherited arm state")
        launch_time = float(data.time)
        release_at = launch_time + release_after
        free_joint = data.joint("flight")
        free_joint.qpos[:] = [*p, 1., 0., 0., 0.]
        free_joint.qvel[:] = [*v, 0., 0., 0.]
        flight_dof = model.joint("flight").dofadr[0]
        data.qacc_warmstart[flight_dof:flight_dof + 6] = 0.
        mujoco.mj_forward(model, data)
        if base_controller is not None:
            base_controller.begin(data)
    else:
        data=launch(model,p,v)
    if initial_arm_q is not None:
        joint_targets = np.asarray(initial_arm_q, dtype=float)
        joints = [model.joint(f"joint{i}") for i in range(1, 8)]
        ids = [model.actuator(f"act{i}").id for i in range(1, 8)]
        if joint_targets.shape != (7,) or not np.isfinite(joint_targets).all():
            raise ValueError("Initial arm posture requires seven finite angles")
        if np.any(joint_targets < model.actuator_ctrlrange[ids, 0]) or np.any(
            joint_targets > model.actuator_ctrlrange[ids, 1]
        ):
            raise ValueError("Initial arm posture exceeds actuator travel")
        data.qpos[[joint.qposadr[0] for joint in joints]] = joint_targets
        data.ctrl[ids] = joint_targets
        mujoco.mj_forward(model, data)
        data.ctrl[ids] += data.qfrc_bias[[joint.dofadr[0] for joint in joints]] / model.actuator_gainprm[ids, 0]
        mujoco.mj_forward(model, data)
    if launch_rotation is not None:
        quat, angular_velocity = launch_rotation
        data.joint("flight").qpos[3:] = quat
        data.joint("flight").qvel[3:] = angular_velocity
        mujoco.mj_forward(model, data)
    rotation_track = getattr(observer, "rotation_track", None)
    tracker=ArmReferenceTracker(model) if tracker_factory is None else tracker_factory(model)
    if predictive and hasattr(tracker, 'enabled'):
        tracker.enabled = False
    if getattr(base_controller, "checked_handover", False):
        tracker.checked_handover = True
        tracker.refine = False
    hand=LeapHand(model)
    hand_controller=None if hand_controller_factory is None else hand_controller_factory(model,hand)
    active=mode.startswith("mpc")
    mpc=planner_factory(model,data,.2 if mode=="mpc_match" else 0.,acceleration_limit=mpc_acceleration_limit,follow_through=follow_through,approach=approach,
                    velocity_selection=velocity_selection)
    visual_brake = None
    if visual_brake_factory is not None:
        if not getattr(tracker, 'supports_prior_command_wall', False):
            raise ValueError('Visual braking requires the native shared arm command deadline')
        visual_brake = visual_brake_factory(model, mpc.checker)
        visual_launch_s = float(data.time)
        visual_applied_s = visual_last_issued_s = visual_floor_s = visual_stock_scheduled_s = None
        visual_driven_reference = None
    entry = EntryTrigger(model, mpc.checker) if approach is not None and approach.entry else None
    last_applied = None
    close_reason = None
    tactile_decision = None
    measured_fraction = actual_tilt = contact_ball_speed = None
    reference=hold_plan(model,data)
    home_palm = data.body("hand/palm_lower")
    home_capture = home_palm.xpos + home_palm.xmat.reshape(3, 3) @ mpc.checker.local_capture
    home_height = home_capture[2]
    interception_height = home_height
    if intercept_origin is not None and horizontal_approach is None:
        interception_height = float(intercept_origin[2])
    if horizontal_approach is not None:
        direction = np.asarray(horizontal_approach, dtype=float)
        if (observer is None or direction.shape != (3,) or not np.isfinite(direction).all()
                or abs(direction[2]) > 1e-12 or abs(np.linalg.norm(direction) - 1.) > 1e-9):
            raise ValueError("Observed front catch requires a horizontal inward unit normal")
        plane_level = float(direction @ (home_capture if intercept_origin is None else intercept_origin))
    nominal = None
    if observer is None:
        roots = np.roots([.5 * model.opt.gravity[2], v[2], p[2] - home_height])
        times = [float(r.real) for r in roots if abs(r.imag) < 1e-9 and r.real > 0
                 and v[2] + model.opt.gravity[2] * r.real < 0]
        nominal = min(times) if times else .5
    # Observed trials use a fixed free-flight timeout, independent of launch state.
    flight_deadline = nominal + 2.3 if observer is None else 2.5
    robot_view = mujoco.MjData(model) if observer is not None else None
    first_applied = first_application_time = None
    projectile=model.geom("projectile").id;floor=model.geom("floor").id
    palm=model.body("hand/palm_lower").id
    hand_geoms={i for i,b in enumerate(model.geom_bodyid) if (model.body(b).name or "").startswith("hand/")}
    fingers={i for i in hand_geoms if model.geom_bodyid[i]!=palm}
    pending=None
    accepted=not active
    braking=False
    braking_start=braking_reason=None
    buffering_started=False
    first_contact=close=origin=None
    shadow_engaged = False
    shadow_contact = None
    shadow_object, shadow_velocity = np.zeros(7), np.zeros(6)
    shadow_step = mujoco.MjData(model) if predictive else None
    precontact_ball_velocity = None
    normal_speed=None
    grounded=False;continuous=True
    release_pose = None
    release_motion_checked = False
    early_release_checked = False
    release_tip_reference = None
    release_tip = {}
    hold_samples = 0
    drift=peak_speed=peak_accel=peak_force=force_fraction=0.
    impulse=0.
    margin=float("inf")
    overrun=applied=0
    solves=[];trace=[]
    dt=model.opt.timestep
    tick=round(mpc.period/dt)
    if frame_observer is not None:
        frame_observer(model,data,dict(first_contact_s=None,close_s=None,drift_mm=0.,
            floor=False,finger_contact=False,plans_applied=0))
    stop_fallbacks = 0
    def stop_reference(t):
        nonlocal stop_fallbacks
        if follow_through is not None:
            q = data.qpos[tracker.qadr].copy()
            v = data.qvel[tracker.dofs].copy()
            if follow_through.fits(q, v, mpc.checker.lower, mpc.checker.upper):
                return follow_through.reference_from_state(t, q, v)
            stop_fallbacks += 1
        return braking_reference(model, data, t)

    while data.time < (sequence_end if sequence else
                       first_contact + 2.3 if first_contact is not None else flight_deadline) - dt/2:
        t=float(data.time)
        releasing = sequence and t >= release_at - 1.e-9
        known = first_contact if first_contact is not None and t >= first_contact + contact_detection_delay - 1.e-10 else None
        arm_known = known if shadow_contact is None else shadow_contact if known is None else min(known, shadow_contact)
        camera_tick = round(t/dt) % tick == 0
        control_data = data
        if observer is not None and (first_contact is None or predictive) and not (sequence and (grounded or releasing)):
            if camera_tick and known is None:
                if rotation_track is not None:
                    rotation_track.sample(t, data.joint("flight").qpos[3:])
                estimate = observer.sample(t, data.joint("flight").qpos[:3])
                if estimate is not None:
                    crossing = (estimate.descending_crossing(interception_height) if horizontal_approach is None
                                else estimate.horizontal_crossing(direction, plane_level))
                    if crossing is not None:
                        nominal = crossing
            # Neither the pre-contact tracker nor its one-step dynamics probe may
            # anticipate impact by inspecting the simulator projectile.
            mujoco.mj_copyData(robot_view, model, data)
            robot_view.joint("flight").qpos[:] = [4., 4., 4., 1., 0., 0., 0.]
            robot_view.joint("flight").qvel[:] = 0.
            if predictive and observer.estimate is not None:
                # The model may use the *estimated* disturbance, never the
                # simulator's true externally applied wind force.
                ball_body = model.body('projectile')
                robot_view.xfrc_applied[ball_body.id, :] = 0.
                robot_view.xfrc_applied[ball_body.id, :3] = float(ball_body.mass[0]) * (
                    observer.estimate.gravity - model.opt.gravity)
                p_est, v_est = observer.estimate.at(t)
                if not shadow_engaged:
                    palm_now = data.body(palm)
                    delta = p_est - (palm_now.xpos + palm_now.xmat.reshape(3, 3) @ mpc.checker.local_capture)
                    shadow_engaged = bool(delta @ delta <= .10**2 and v_est @ palm_now.xmat.reshape(3, 3)[:, 2] > 0.)
                if shadow_engaged:
                    if shadow_contact is None:
                        shadow_object[:] = [*p_est, 1., 0., 0., 0.]
                        shadow_velocity[:] = [*v_est, 0., 0., 0.]
                    robot_view.joint('flight').qpos[:] = shadow_object
                    robot_view.joint('flight').qvel[:] = shadow_velocity
            mujoco.mj_forward(model, robot_view)
            control_data = robot_view
        if base_controller is not None:
            estimate = observer.estimate if (known is None if predictive else first_contact is None) and not grounded and not releasing else None
            base_controller.command(control_data, t, estimate)
            if getattr(base_controller, "arm_feedforward", False):
                tracker.base_acceleration = (base_controller.dofs, base_controller.commanded_acceleration(t))
        short_crossings = None
        if camera_tick and base_controller is not None and estimate is not None:
            crossing_schedule = getattr(base_controller, "short_crossings", None)
            if crossing_schedule is not None:
                short_crossings = crossing_schedule(estimate)
                if short_crossings:
                    nominal = short_crossings[len(short_crossings) // 2]
        if active and not (sequence and (grounded or releasing)):
            aborted = bool(getattr(base_controller, "abort_catch", False))
            if aborted:
                pending=None; accepted=False
                if not braking:
                    reference=stop_reference(t);braking=True
                    braking_start,braking_reason=t,"base_deadline_abort"
            if arm_known is not None and (not braking or (buffer_factory is not None and not buffering_started)):
                reference=(stop_reference(t) if buffer_factory is None else
                           buffer_factory(model,data,t,velocity))
                pending=None;braking=True
                buffering_started=buffer_factory is not None
                braking_start,braking_reason=t,"contact"
            if not braking and isinstance(reference,AccelerationReference) and t>=reference.intercept_time-1e-10:
                reference=stop_reference(t);pending=None;braking=True
                braking_start,braking_reason=t,"scheduled"
                if visual_brake is not None:
                    visual_stock_scheduled_s = t
            if pending is not None and t>=pending.observation_time-1e-10:
                reference=pending;pending=None;accepted=True;applied+=1
                last_applied = reference
                if visual_brake is not None:
                    visual_applied_s = t
                if hasattr(mpc, "on_applied"):
                    mpc.on_applied(reference, t)
                if first_applied is None:
                    first_applied, first_application_time = reference, t
            if not braking and (known is None if predictive else first_contact is None) and camera_tick and nominal is not None and t < nominal + .25:
                if observer is None:
                    position, velocity = data.joint("flight").qpos[:3], data.joint("flight").qvel[:3]
                    durations = None
                else:
                    position, velocity = observer.estimate.at(t)
                    if short_crossings is not None:
                        durations = [stamp - t - mpc.period for stamp in short_crossings
                                     if .085 <= stamp - t - mpc.period <= .55]
                    elif horizontal_approach is None:
                        height = getattr(base_controller, "intercept_height", interception_height)
                        durations = crossing_durations(observer.estimate, height, height_offsets, t, mpc.period)
                    else:
                        times = [observer.estimate.horizontal_crossing(direction, plane_level + offset)
                                 for offset in height_offsets]
                        durations = [stamp-t-mpc.period for stamp in times if stamp is not None
                                     and .10 <= stamp-t-mpc.period <= 1.20]
                solve_cpu_start = time.process_time()
                plan,info=mpc.solve(control_data,position,velocity,t,reference,durations=durations)
                solve_cpu = time.process_time() - solve_cpu_start
                measured_overrun=info["wall_s"]>mpc.period
                # 诊断回放可使用已记录的决策，隔离记录开销对控制时序的影响。
                step=round(t/dt)
                extending=solver_schedule is not None and step not in solver_schedule
                if extending and not allow_schedule_extension:raise ValueError("Recorded solver schedule ended before contact")
                missed=(measured_overrun and timing.mode() != 'fixed') if solver_schedule is None or extending else solver_schedule[step]
                overrun+=int(missed)
                solves.append(dict(seed=seed,scenario=scenario,kind=kind,mode=mode,time_s=t,
                    wall_ms=1000*info["wall_s"],cpu_ms=1000*solve_cpu,feasible=info["feasible_candidates"],overrun=int(missed),
                    measured_overrun=int(measured_overrun),decision_source=("fixed" if timing.mode() == 'fixed' and solver_schedule is None
                        else "measured_extension" if extending else "measured" if solver_schedule is None else "recorded")))
                if not missed and plan is not None:
                    pending=plan
        if close is None and not getattr(base_controller, "abort_catch", False):
            trigger=t>=nominal-.04 if mode=="static_predict" else known is not None
            reason = None
            if entry is not None and accepted:
                reason = entry.decision(model, data, t, known)
                trigger = reason is not None
            if trigger and accepted:
                close=t
                close_reason = reason or ("predicted_time" if mode == "static_predict" else "contact")
            elif (observed_tactile_fallback is not None and not accepted and first_contact is not None
                    and tactile_decision is None and not releasing):
                hand_only = bool(touching) and touching <= hand_geoms
                palm_state = data.body(palm)
                rotation = palm_state.xmat.reshape(3, 3)
                center = palm_state.xpos + rotation @ mpc.checker.local_capture
                state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
                gate_state = np.empty(mujoco.mj_stateSize(model, state_spec))
                mujoco.mj_getState(model, data, gate_state, state_spec)
                gate_frames = np.asarray([np.r_[stamp, point] for stamp, point in observer.frames])
                prior_reference, prior_plans = reference, applied
                tactile_decision = observed_tactile_fallback.decide(observer, now=t, first_touch=first_contact,
                    timestep=dt, hand_only=hand_only, palm_center=center, palm_normal=rotation[:, 2])
                if tactile_decision['applied']:
                    close = t
                    close_reason = 'observed_tactile_fallback'
                tactile_decision.update(pre_gate_state_sha256=sha256(gate_state.tobytes()).hexdigest(),
                                        delivered_track_sha256=sha256(gate_frames.tobytes()).hexdigest(),
                                        arm_q_rad=data.qpos[tracker.qadr].tolist(),
                                        arm_qvel_rad_s=data.qvel[tracker.dofs].tolist(),
                                        arm_reference_type=type(prior_reference).__name__,
                                        plans_at_decision=prior_plans,
                                        arm_reference_unchanged=reference is prior_reference and applied == prior_plans)
        if releasing:
            if release_pose is None:
                release_pose = data.ctrl[hand.ids].copy()
                reference = stop_reference(t)
            tip = None
            if (early_release_motion is not None and not release_motion_checked and not early_release_checked
                    and t >= release_at + early_delay - 1.e-9):
                early_release_checked = True
                if touching & hand_geoms:
                    tip = early_callback(model, data, t, sequence_end, mpc.checker)
                    release_motion_checked = tip is not None
            if release_motion is not None and not release_motion_checked and t >= release_at + release_motion_delay - 1.e-9:
                release_motion_checked = True
                if touching & hand_geoms:
                    tip = release_motion(model, data, t)
            if tip is not None:
                reference = tip
                if isinstance(reference, StopReference):
                    release_tip_reference = reference
                    angle = float(data.qpos[tracker.qadr[5]])
                    end = reference.reference(reference.start + reference.duration)[0][5]
                    release_tip.update(release_tip_start_s=t, release_tip_joint6_target_rad=angle,
                                       release_tip_joint6_delta_rad=float(end - angle))
            hand.command(control_data, release_pose, hand.open_pose, (t - release_at) / .28)
            if release_reset is not None and (getattr(base_controller, "retention_preshape_angle", None) is not None
                    or (hasattr(release_reset, "admits_hand") and release_reset.admits_hand(hand_controller))):
                reset_reference = release_reset.update(data, mpc.checker, t, release_at, sequence_end,
                                                       bool(touching & hand_geoms), tip_reference=release_tip_reference)
                if reset_reference is not None:
                    reference = reset_reference
        elif close is not None:
            if hand_controller is None:
                hand.command(data,hand.open_pose,hand.closed,(t-close)/closure_duration)
            else:
                hand_controller.command(model,data,t-close)
        elif hand_controller is not None and nominal is not None:
            if sequence:
                hand_controller.prepare(model, control_data, t - launch_time, nominal - launch_time)
            else:
                hand_controller.prepare(model,control_data,t,nominal)
        if hasattr(reference,"update"):
            reference.update(model,data,t)
        visual_probe_wall = None
        if (visual_brake is not None and not braking and first_contact is None and not grounded and not releasing
                and not visual_brake.shadow_complete and observer.estimate is not None):
            live = (reference is last_applied and isinstance(reference, AccelerationReference)
                    and reference.incoming_speed > 0. and control_data is robot_view)
            visual_stop, visual_event, visual_probe_wall = visual_brake.propose(
                t, visual_launch_s, control_data, observer, reference if live else None, visual_applied_s,
                visual_last_issued_s if reference is visual_driven_reference else None, tracker, follow_through)
        visual_commanded_stop = visual_probe_wall is not None and visual_stop is not None and visual_brake.mode == 'active'
        if visual_probe_wall is None:
            tracker.command(control_data,reference,t)
        else:
            tracker.command(control_data, visual_stop if visual_commanded_stop else reference, t, prior_wall_s=visual_probe_wall)
            if visual_brake.finish(visual_event, tracker, visual_commanded_stop):
                reference = visual_stop
                pending = None
                braking = True
                braking_start, braking_reason = t, 'visual'
        if visual_brake is not None and not tracker.last_missed:
            if not braking and reference is last_applied:
                visual_driven_reference, visual_last_issued_s = reference, t
            if not releasing and visual_brake.first_committed is not None and visual_brake.first_effective_command is None:
                visual_brake.mark_effective_command(t, not np.array_equal(tracker.previous_control, control_data.ctrl[tracker.ids]))
        if control_data is not data:
            if predictive and close is not None and not releasing:
                data.ctrl[tracker.ids] = control_data.ctrl[tracker.ids]
                if base_controller is not None:
                    data.ctrl[base_controller.ids] = control_data.ctrl[base_controller.ids]
            else:
                data.ctrl[:] = control_data.ctrl
        velocity=data.qvel.copy()
        if pre_step_observer is not None:
            pre_step_observer(model, data)
        if predictive and shadow_engaged and not releasing:
            mujoco.mj_copyData(shadow_step, model, robot_view)
            shadow_step.ctrl[:] = data.ctrl
            mujoco.mj_step(model, shadow_step)
            shadow_object[:] = shadow_step.joint('flight').qpos
            shadow_velocity[:] = shadow_step.joint('flight').qvel
            if shadow_contact is None and contacts_with(shadow_step, projectile) & hand_geoms:
                shadow_contact = t
        mujoco.mj_step(model,data)
        if release_reset is not None and releasing:
            release_reset.sample(data)
        touching=contacts_with(data,projectile)
        onset=first_contact is None and not releasing and bool(touching&hand_geoms)
        if onset:
            first_contact=t
            if sequence and release_dwell is not None:
                release_at = min(release_at, t + release_dwell)
            flight_dof = model.joint("flight").dofadr[0]
            ball_velocity = velocity[flight_dof:flight_dof + 3]
            precontact_ball_velocity = ball_velocity.tolist()
            if approach is not None:
                palm_state = data.body(palm)
                rotation = palm_state.xmat.reshape(3, 3)
                center = palm_state.xpos + rotation @ mpc.checker.local_capture
                jac = np.empty((3, model.nv))
                mujoco.mj_jac(model, data, jac, None, center, palm)
                contact_ball_speed = float(np.linalg.norm(ball_velocity))
                if contact_ball_speed > 1e-9:
                    measured_fraction = float((jac @ velocity) @ ball_velocity / contact_ball_speed**2)
                actual_tilt = float(np.rad2deg(np.arccos(np.clip(rotation[:, 2] @ mpc.orientation[:, 2], -1., 1.))))
        if hand_controller is not None and (observer is None or known is not None or (not predictive and first_contact is not None)):
            # 已解出的真实接触力只影响下一物理步，避免使用未来接触信息。
            hand_controller.observe(model,data,velocity=velocity)
        if first_contact is not None and t<first_contact+.1-1e-10:
            normal_load=0.
            for i,c in enumerate(data.contact):
                if projectile not in (c.geom1,c.geom2):continue
                other=c.geom2 if c.geom1==projectile else c.geom1
                if other not in hand_geoms:continue
                if c.efc_address>=0:
                    wrench=np.empty(6);mujoco.mj_contactForce(model,data,i,wrench)
                    normal_load+=max(0.,wrench[0])
                if onset and c.dist<=0:
                    jo,jh=np.empty((3,model.nv)),np.empty((3,model.nv))
                    mujoco.mj_jac(model,data,jo,None,c.pos,model.body("projectile").id)
                    mujoco.mj_jac(model,data,jh,None,c.pos,model.geom_bodyid[other])
                    speed=abs(float(c.frame[:3]@((jo-jh)@velocity)))
                    normal_speed=max(normal_speed or 0.,speed)
            peak_force=max(peak_force,normal_load);impulse+=normal_load*dt
        if not releasing:
            if visual_brake is not None and not grounded and floor in touching:
                visual_floor_s = t
            grounded |= floor in touching
        peak_speed=max(peak_speed,float(max(abs(data.qvel[tracker.dofs]))))
        arm_acceleration = abs((data.qvel[tracker.dofs] - velocity[tracker.dofs]) / dt)
        peak_accel = max(peak_accel, float(max(arm_acceleration)))
        if arm_acceleration_observer is not None:
            arm_acceleration_observer(t, releasing, arm_acceleration)
        force_fraction=max(force_fraction,float(max(abs(data.actuator_force[tracker.ids])/
            np.max(abs(model.actuator_forcerange[tracker.ids]),axis=1))))
        q=data.qpos[tracker.qadr]
        margin=min(margin,float(min(np.r_[q-mpc.checker.lower,mpc.checker.upper-q])))
        if step_observer is not None and first_contact is not None:
            step_observer(model,data,t,first_contact,close,velocity,reference)
        mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
        palm_state=data.body(palm)
        relative=palm_state.xmat.reshape(3,3).T@(data.body("projectile").xpos-palm_state.xpos)
        anchor = first_contact if first_contact is not None else nominal
        hold_start = anchor + .3 if anchor is not None else float("inf")
        if t+dt>=hold_start-1e-10 and not releasing:
            if origin is None:origin=relative.copy()
            hold_samples += 1
            drift=max(drift,float(np.linalg.norm(relative-origin)))
            continuous &= bool(touching&fingers)
        if round((t+dt)/dt)%5==0:
            trace.append(dict(seed=seed,scenario=scenario,mode=mode,time_s=t+dt,accepted=int(accepted),
                finger_contact=int(bool(touching&fingers)),floor=int(floor in touching),
                object_palm_x_mm=1000*relative[0],object_palm_y_mm=1000*relative[1],object_palm_z_mm=1000*relative[2],drift_mm=1000*drift))
        # 完整状态记录在物理步和运动学更新后执行，观察器不参与控制。
        if frame_observer is not None:
            frame_observer(model,data,dict(first_contact_s=first_contact,close_s=close,drift_mm=1000*drift,
                floor=bool(floor in touching),finger_contact=bool(touching&fingers),plans_applied=applied,
                applied_reference=last_applied,first_application_s=first_application_time,
                braking_start_s=braking_start,braking_reason=braking_reason,
                release_s=release_at if sequence else None))
        if grounded and not sequence:break
    physically_held = first_contact is not None and not grounded and continuous and drift <= .025
    if sequence:
        physically_held &= hold_samples >= round(.45 / dt)
    tactile_admitted = tactile_decision is not None and tactile_decision['applied']
    held, qualified = catch_scores(physically_held, accepted or tactile_admitted, peak_speed, peak_accel,
                                   margin, force_fraction)
    diagnostics = {}
    if approach is not None:
        diagnostics = dict(close_reason=close_reason,
            close_minus_contact_ms=None if close is None or first_contact is None else 1000*(close-first_contact),
            last_target_fraction=None if last_applied is None else last_applied.match_fraction,
            last_predicted_speed=None if last_applied is None else last_applied.incoming_speed,
            measured_fraction=measured_fraction, actual_tilt_deg=actual_tilt, contact_ball_speed=contact_ball_speed)
    if observed_tactile_fallback is not None:
        diagnostics['tactile_fallback'] = tactile_decision
        planned_held, planned_qualified = catch_scores(physically_held, accepted, peak_speed, peak_accel,
                                                       margin, force_fraction)
        diagnostics.update(active_mpc_held=int(planned_held), active_mpc_qualified=int(planned_qualified))
    if observer is not None:
        diagnostics.update(physical_hold=int(physically_held), first_application_s=first_application_time,
            first_selected_s=None if first_applied is None else first_applied.intercept_time,
            first_planned_height_offset_m=None if first_applied is None else first_applied.point[2] - home_height)
    if velocity_selection is not None:
        diagnostics.update(
            predicted_match=None if last_applied is None else last_applied.predicted_match,
            predicted_normal_speed=None if last_applied is None else last_applied.predicted_normal_speed,
            planned_stop_margin_rad=None if last_applied is None else last_applied.stop_margin)
    if release_reset is not None:
        diagnostics.update(release_reset=release_reset.readings)
    if visual_brake is not None:
        diagnostics['visual_brake'] = visual_brake.summary(first_contact, visual_floor_s, release_at if sequence else None,
                                                          visual_stock_scheduled_s)
    if release_tip:
        diagnostics.update(release_tip=release_tip)
    return dict(**diagnostics,seed=seed,scenario=scenario,kind=kind,mode=mode,accepted=int(accepted),contacted=int(first_contact is not None),
        held=int(held),qualified=int(qualified),first_contact_s=first_contact,close_s=close,
        precontact_ball_velocity=precontact_ball_velocity,
        first_normal_relative_speed_m_s=normal_speed,peak_normal_first100ms_N=peak_force,normal_impulse_first100ms_Ns=impulse,
        drift_mm=1000*drift,peak_speed=peak_speed,peak_accel=peak_accel,force_fraction=force_fraction,
        joint_margin_rad=margin,stop_fallbacks=stop_fallbacks,qp_calls=len(solves),qp_overruns=overrun,plans_applied=applied),solves,trace


def summarize(rows,solves):
    summary=[]
    for seed in sorted(set(r["seed"] for r in rows)):
        for kind in ("near","far","urgent"):
            for mode in ("static_predict","static_contact","mpc_stop","mpc_match"):
                group=[r for r in rows if (r["seed"],r["kind"],r["mode"])==(seed,kind,mode)]
                speed=[r["first_normal_relative_speed_m_s"] for r in group if r["first_normal_relative_speed_m_s"] is not None]
                force=[r["peak_normal_first100ms_N"] for r in group if r["contacted"]]
                calls=[r["wall_ms"] for r in solves if (r["seed"],r["kind"],r["mode"])==(seed,kind,mode)]
                summary.append(dict(seed=seed,kind=kind,mode=mode,n=len(group),accepted=sum(r["accepted"] for r in group),
                    contacted=sum(r["contacted"] for r in group),held=sum(r["held"] for r in group),qualified=sum(r["qualified"] for r in group),
                    median_normal_speed=median(speed) if speed else None,median_peak_normal_N=median(force) if force else None,
                    median_qp_ms=median(calls) if calls else None,qp_overruns=sum(r["qp_overruns"] for r in group)))
    return summary


def plot(path,summary):
    seed=max(int(r["seed"]) for r in summary)
    near=[r for r in summary if r["kind"]=="near" and int(r["seed"])==seed]
    height=170+40*len(near)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="Arial" fill="#18364a">',
         f'<text x="25" y="35" font-size="22">Course-based QP-MPC: ball trajectory seed {seed}</text>',
         '<text x="25" y="62" font-size="13">20 ms computation delay. Contact-triggered closure for both MPC variants. Matching target: 20% of ball velocity.</text>']
    columns=((25,"Strategy"),(230,"Applied"),(350,"Held 2 s"),(480,"Qualified"),(600,"Normal speed (m/s)"),(820,"Peak force (N)"),(980,"QP (ms)"))
    for x,label in columns:svg.append(f'<text x="{x}" y="105" font-size="13" font-weight="bold">{label}</text>')
    for i,r in enumerate(near):
        speed="-" if r["median_normal_speed"] is None else f'{r["median_normal_speed"]:.2f}'
        force="-" if r["median_peak_normal_N"] is None else f'{r["median_peak_normal_N"]:.1f}'
        solve="-" if r["median_qp_ms"] is None else f'{r["median_qp_ms"]:.2f}'
        values=(r["mode"],f'{r["accepted"]}/{r["n"]}',f'{r["held"]}/{r["n"]}',f'{r["qualified"]}/{r["n"]}',speed,force,solve)
        for (x,_),value in zip(columns,values):svg.append(f'<text x="{x}" y="{144+40*i}" font-size="14">{value}</text>')
    svg.append(f'<text x="25" y="{height-20}" font-size="13">Qualified includes actual joint limits and collision acceleration. Force values are medians of first-100-ms normal-load peaks.</text></g></svg>')
    path.write_text("\n".join(svg),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[800,801])
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    model=build_scene("ball");data=initial(model);palm=data.body("hand/palm_lower")
    center=palm.xpos+palm.xmat.reshape(3,3)@np.array([0.,-.055,-.08])
    rows,solves,traces=[],[],[]
    for seed in args.seeds:
        for scenario,kind,p,v in scenarios(center,model.opt.gravity,seed=seed):
            for mode in ("static_predict","static_contact","mpc_stop","mpc_match"):
                row,calls,trace=run_case(model,p,v,scenario,kind,seed,mode)
                rows.append(row);solves.extend(calls);traces.extend(trace)
            print(seed,scenario,[(r["mode"],r["held"]) for r in rows[-4:]],flush=True)
    summary=summarize(rows,solves)
    write_rows(args.output_dir/"trials.csv",rows)
    write_rows(args.output_dir/"solver_times.csv",solves)
    write_rows(args.output_dir/"time_series.csv",traces)
    write_rows(args.output_dir/"summary.csv",summary)
    plot(args.output_dir/"catching_mpc_en.svg",summary)
    for r in summary:
        if r["kind"]=="near":print(r)
