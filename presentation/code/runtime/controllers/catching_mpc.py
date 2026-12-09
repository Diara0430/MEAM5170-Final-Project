"""两段加速度的线性化滚动时域 QP。

对应 Lecture 12 的有限时域状态约束和 Lecture 13 的雅可比任务跟踪。
每个候选优化14个变量，状态使用双积分模型；实际机器人由逆动力学反馈跟踪。
"""
from dataclasses import dataclass
import time

import mujoco
import numpy as np
import osqp
from scipy import sparse

from controllers.intercept_planner import InterceptPlanner


QP_ACCEPTED_RESIDUAL = 2e-4


def outside_terminal_box(rows, target, tolerance, acceleration_limit):
    """Return true if an axis of the terminal band is unreachable even with solver slack."""
    # An accepted OSQP point can exceed both its acceleration bounds and each
    # terminal row by QP_ACCEPTED_RESIDUAL. Inflate both before excluding it.
    radius = np.abs(rows).sum(axis=1) * (acceleration_limit + QP_ACCEPTED_RESIDUAL)
    return bool(np.any(np.abs(target) > radius + tolerance + QP_ACCEPTED_RESIDUAL + 1.e-9))


@dataclass
class AccelerationReference:
    observation_time: float
    intercept_time: float
    point: np.ndarray
    palm_rotation: np.ndarray
    q0: np.ndarray
    v0: np.ndarray
    first: np.ndarray
    second: np.ndarray
    match_fraction: float = 0.0
    incoming_speed: float = 0.0
    predicted_match: float | None = None
    predicted_normal_speed: float | None = None
    stop_margin: float | None = None
    timing_half_width_s: float | None = None

    def reference(self,t):
        duration=self.intercept_time-self.observation_time
        s=float(np.clip(t-self.observation_time,0.,duration))
        h=duration/2
        if s<=h:
            q=self.q0+self.v0*s+.5*self.first*s*s
            v=self.v0+self.first*s
            a=self.first
        else:
            tail=s-h
            middle_q=self.q0+self.v0*h+.5*self.first*h*h
            middle_v=self.v0+self.first*h
            q=middle_q+middle_v*tail+.5*self.second*tail*tail
            v=middle_v+self.second*tail
            a=self.second
        if t>=self.intercept_time:
            q=q+v*max(0.,t-self.intercept_time)
            a=np.zeros(7)
        return q,v,a


class CatchingMPC:
    period=.020
    default_terminal_screen = False
    fast_demo = False

    def __init__(self,model,data,velocity_match=.2,acceleration_limit=4.,follow_through=None,approach=None,velocity_selection=None, *,
                 planning_speed_limit=1., orientation_tolerance=.03, contact_selector=None, workspace_body=None,
                 certified_terminal_screen=None):
        if not np.isfinite(velocity_match) or not 0<=velocity_match<=1:
            raise ValueError("Velocity matching fraction must be in [0,1]")
        if not np.isfinite(acceleration_limit) or acceleration_limit<=0:
            raise ValueError("Positive finite planning acceleration limit required")
        if not (0 < planning_speed_limit <= 1 and 0 < orientation_tolerance <= .15):
            raise ValueError("Invalid planning speed limit or orientation tolerance")
        self.contact_selector = contact_selector
        self.certified_terminal_screen = self.default_terminal_screen if certified_terminal_screen is None else bool(certified_terminal_screen)
        self.terminal_screen_tested = 0
        self.terminal_screen_rejected = 0
        self.planning_speed_limit = planning_speed_limit
        self.orientation_tolerance = orientation_tolerance
        self.model=model
        self.checker=InterceptPlanner(model,data,workspace_body=workspace_body)
        self.match=velocity_match
        self.acceleration_limit=acceleration_limit
        self.follow_through=follow_through
        self.approach=approach
        self.velocity_selection = velocity_selection
        if velocity_selection is not None and follow_through is None:
            raise ValueError("Velocity-aware selection requires a stopping model")
        self.orientation=data.body(self.checker.palm).xmat.reshape(3,3).copy()
        self.ids=[model.actuator(f"act{i}").id for i in range(1,8)]
        self.force_limits=model.actuator_forcerange[self.ids]
        self.last_solution=None

    @staticmethod
    def maps(t,h):
        """从两段恒定关节加速度到时刻 t 的位置、速度增量。"""
        if t<=h:
            return np.hstack((.5*t*t*np.eye(7),np.zeros((7,7)))),np.hstack((t*np.eye(7),np.zeros((7,7))))
        return np.hstack((h*(t-.5*h)*np.eye(7),.5*(t-h)**2*np.eye(7))),np.hstack((h*np.eye(7),(t-h)*np.eye(7)))

    @staticmethod
    def incremental_rows(jac, qmap, vmap, duration, margin):
        """Multiply the diagonal blocks directly, without building two additional dense maps."""
        half = duration / 2
        early = duration - margin
        if early <= half:
            q_early, v_early = CatchingMPC.maps(early, half)
            return jac @ (q_early - qmap), jac @ (v_early - vmap)
        left = half * (early - .5 * half) - qmap[0, 0]
        right = .5 * (early - half)**2 - qmap[0, 7]
        early_position = np.empty((3, 14))
        early_position[:, :7] = left * jac
        early_position[:, 7:] = right * jac
        early_velocity = np.zeros_like(early_position)
        early_velocity[:, 7:] = (early - half - vmap[0, 7]) * jac
        return early_position, early_velocity

    def solve(self,data,p,v,now,previous,durations=None, *, fixed_target=None, speed_request=None,
              terminal_velocity=None, _relaxed=False):
        start=time.perf_counter()
        terminal_tolerance = .08 if _relaxed else .005
        profile = getattr(self, "planning_profile", None)
        problem_probe = getattr(self, "planning_problem_probe", None)
        candidate_counts = getattr(self, "planning_candidate_counts", None)
        if candidate_counts is not None:
            candidate_counts['solve_calls'] += 1
        m=self.model
        ck=self.checker
        q_now=data.qpos[ck.qadr].copy()
        v_now=data.qvel[ck.dofs].copy()
        _,_,old_acc=previous.reference(now)
        # 新解在一个控制周期后可用，优化起点先预测到该时刻。
        lag=self.period
        q0=q_now+lag*v_now+.5*lag*lag*old_acc
        v0=v_now+lag*old_acc
        palm=data.body(ck.palm)
        capture=palm.xpos+palm.xmat.reshape(3,3)@ck.local_capture
        workspace_origin = 0. if ck.workspace_body is None else data.body(ck.workspace_body).xpos
        jp,jr=np.empty((3,m.nv)),np.empty((3,m.nv))
        mujoco.mj_jac(m,data,jp,jr,capture,ck.palm)
        j=jp[:,ck.dofs];r=jr[:,ck.dofs]
        terminal_jac = np.empty_like(jp) if self.velocity_selection is not None else None
        capture0=capture+j@(q0-q_now)
        orientation_error=.5*np.cross(palm.xmat.reshape(3,3).T,self.orientation.T).sum(axis=0)-r@(q0-q_now)
        inertia=np.empty((m.nv,m.nv))
        mujoco.mj_fullM(m,data,inertia)
        mass=inertia[np.ix_(ck.dofs,ck.dofs)]
        bias=data.qfrc_bias[ck.dofs]-data.qfrc_passive[ck.dofs]
        torque_map=sparse.block_diag((mass,mass)).toarray()
        best=None;best_score=float("inf")
        shortlist = [] if self.contact_selector is not None else None
        solved=0
        if durations is None:
            durations = (.12,.18,.24,.30,.36,.42,.48,.54,.60,.66)
        adjust_target = getattr(self.contact_selector, "adjust_target", None)
        timing_half_width = getattr(self.contact_selector, "timing_half_width", None)
        palm_cost_target = getattr(self.approach, 'palm_cost_target', None)
        incremental_timing = getattr(self.contact_selector, "incremental_timing", False)
        optimized_timing = getattr(self.contact_selector, "optimized_timing", False)
        velocity_drift = j @ v0 if optimized_timing else None
        zero_velocity_error = np.zeros(3) if optimized_timing else None
        for duration in durations:
            flight_time=lag+duration
            ball_acceleration = getattr(self, 'ball_acceleration', None)
            ball_acceleration = m.opt.gravity if ball_acceleration is None else ball_acceleration
            point=p+v*flight_time+.5*ball_acceleration*flight_time**2
            incoming=v+ball_acceleration*flight_time
            if fixed_target is not None:
                point, incoming = fixed_target
            elif adjust_target is not None:
                point = adjust_target(point, self.orientation[:, 2], now + flight_time)
            if point[2]<ck.radius+.005 or np.linalg.norm(point-workspace_origin)>ck.reach_bound+.002:
                if candidate_counts is not None:
                    candidate_counts['workspace_gate'] += 1
                continue
            if incoming@self.orientation[:,2]<.05:
                if candidate_counts is not None:
                    candidate_counts['palm_direction_gate'] += 1
                continue
            if np.linalg.norm(point-capture0)>.25:
                if candidate_counts is not None:
                    candidate_counts['capture_distance_gate'] += 1
                continue
            target_rotation = self.orientation
            fraction = self.match
            incoming_speed = float(np.linalg.norm(incoming))
            rotation_error = orientation_error
            if self.approach is not None:
                fraction = self.approach.match_fraction(incoming_speed)
                if self.approach.tilt:
                    target_rotation = self.approach.palm_target(self.orientation, incoming)
                    rotation_error = .5 * np.cross(palm.xmat.reshape(3, 3).T, target_rotation.T).sum(axis=0) - r @ (q0 - q_now)
            h=duration/2
            qmap,vmap=self.maps(duration,h)
            a_pos=j@qmap
            b_pos=point-capture0-j@(v0*duration)
            a_vel=j@vmap
            b_vel=fraction*incoming-j@v0
            a_rot=r@qmap
            b_rot=rotation_error-r@(v0*duration)
            # Stateful selectors and problem-recording callbacks must continue
            # to see every ordinary candidate.
            if self.certified_terminal_screen and self.contact_selector is None and problem_probe is None:
                self.terminal_screen_tested += 1
                if (outside_terminal_box(a_pos, b_pos, terminal_tolerance, self.acceleration_limit)
                        or outside_terminal_box(a_rot, b_rot, self.orientation_tolerance, self.acceleration_limit)):
                    self.terminal_screen_rejected += 1
                    continue
            if candidate_counts is not None:
                position_room = self.acceleration_limit * np.abs(a_pos).sum(axis=1) + .005
                rotation_room = self.acceleration_limit * np.abs(a_rot).sum(axis=1) + self.orientation_tolerance
                candidate_counts['qp_candidates'] += 1
                candidate_counts['position_box_infeasible'] += bool(np.any(np.abs(b_pos) > position_room + 1.e-9))
                candidate_counts['rotation_box_infeasible'] += bool(np.any(np.abs(b_rot) > rotation_room + 1.e-9))
            # 终点位置、相对速度、姿态、加速度幅度共同进入二次目标。
            if profile is not None:
                objective_start = time.perf_counter()
            rotation_cost = b_rot
            if palm_cost_target is not None:
                preferred_rotation = palm_cost_target(self.orientation, incoming)
                delta = preferred_rotation - target_rotation
                rotation_cost = b_rot + .5 * np.cross(palm.xmat.reshape(3, 3).T, delta.T).sum(axis=0)
            weights=((a_pos,b_pos,2e4),(a_vel,b_vel,4.),(a_rot,rotation_cost,100.))
            margin_s = None if timing_half_width is None else timing_half_width(now + flight_time, incoming)
            if optimized_timing and margin_s:
                early_position, early_velocity = self.incremental_rows(j, qmap, vmap, duration, margin_s)
                position_drift = margin_s * velocity_drift
                weights = (*weights,
                           (early_position, position_drift, 1e4),
                           (margin_s * a_vel, -position_drift, 1e4),
                           (early_velocity, zero_velocity_error, 1.))
            elif margin_s is not None and (margin_s != 0. or not incremental_timing):
                early_map, early_velocity = self.maps(duration - margin_s, h)
                # The late linearization uses the zero-initial-acceleration
                # stopping reference at the nominal end of the approach.
                late_displacement = margin_s * vmap
                position_drift = margin_s * (j @ v0)
                if incremental_timing:
                    # Keep the box target fixed and penalize only the change
                    # in tracking residual from nominal to early/late.
                    weights = (*weights,
                               (j @ (early_map - qmap), position_drift, 1e4),
                               (margin_s * a_vel, -position_drift, 1e4),
                               (j @ (early_velocity - vmap), np.zeros(3), 1.))
                else:
                    weights = (*weights,
                               (j @ early_map, b_pos + position_drift, 1e4),
                               (j @ (qmap + late_displacement), b_pos - position_drift, 1e4),
                               (j @ early_velocity, b_vel, 1.),
                               (a_vel, b_vel, 1.))
            if self.velocity_selection is not None and self.velocity_selection.prepare_early:
                # Encourage speed along the incoming direction before the terminal point.
                lead = min(.060, duration / 2)
                _, before_map = self.maps(duration - lead, h)
                direction = incoming / incoming_speed
                row = (direction @ j @ before_map).reshape(1, -1)
                target = np.array([fraction * incoming_speed - direction @ (j @ v0)])
                weights = (*weights, (row, target, 8.))
            matrix=.002*np.eye(14)
            linear=np.zeros(14)
            for a,b,w in weights:
                matrix+=w*a.T@a
                linear-=w*a.T@b
            if profile is not None:
                profile[0] += time.perf_counter() - objective_start
            constraint=[np.eye(14),torque_map]
            lower=[np.full(14,-self.acceleration_limit),np.tile(self.force_limits[:,0]-bias,2)]
            upper=[np.full(14,self.acceleration_limit),np.tile(self.force_limits[:,1]-bias,2)]
            for t in np.linspace(duration/4,duration,4):
                qm,vm=self.maps(t,h)
                constraint.extend((qm,vm))
                lower.extend((ck.lower-q0-v0*t,-self.planning_speed_limit-v0))
                upper.extend((ck.upper-q0-v0*t,self.planning_speed_limit-v0))
            constraint.extend((a_pos,a_rot))
            lower.extend((b_pos-terminal_tolerance,b_rot-self.orientation_tolerance))
            upper.extend((b_pos+terminal_tolerance,b_rot+self.orientation_tolerance))
            if speed_request is not None:
                projection, requested = speed_request
                constraint.append((projection @ vmap).reshape(1,-1))
                center_speed = requested - projection @ v0
                lower.append(np.array([center_speed-.015]))
                upper.append(np.array([center_speed+.015]))
            if terminal_velocity is not None:
                constraint.append(a_vel)
                v_target = terminal_velocity-j@v0
                lower.append(v_target-.015)
                upper.append(v_target+.015)
            a=np.vstack(constraint);lo=np.concatenate(lower);hi=np.concatenate(upper)
            if problem_probe is not None:
                problem_probe(margin_s, matrix, linear, a, lo, hi)
            if profile is not None:
                solver_start = time.perf_counter()
            if self.fast_demo:
                from controllers.qp import new_solver
                solver=new_solver()
            else:
                solver=osqp.OSQP()
            solver.setup(P=sparse.csc_matrix(2*matrix),q=2*linear,A=sparse.csc_matrix(a),l=lo,u=hi,
                         verbose=False,polishing=False,max_iter=2000,eps_abs=1e-5,eps_rel=1e-5)
            if self.last_solution is not None:
                solver.warm_start(x=self.last_solution)
            result=solver.solve(raise_error=False)
            if profile is not None:
                profile[1] += time.perf_counter() - solver_start
                profile[2] += 1
            if result.info.status_val!=1:
                if candidate_counts is not None:
                    candidate_counts['qp_status_' + str(result.info.status_val)] += 1
                continue
            x=result.x
            if max(np.max(lo-a@x),np.max(a@x-hi))>QP_ACCEPTED_RESIDUAL:
                if candidate_counts is not None:
                    candidate_counts['qp_residual'] += 1
                continue
            plan=AccelerationReference(now+lag,now+lag+duration,point,target_rotation.copy(),q0,v0,x[:7],x[7:],fraction,incoming_speed)
            plan.timing_half_width_s = margin_s
            if self.follow_through is not None:
                end_q, end_v, _ = plan.reference(plan.intercept_time)
                if not self.follow_through.fits(end_q, end_v, ck.lower, ck.upper):
                    if candidate_counts is not None:
                        candidate_counts['braking_envelope'] += 1
                    continue
            if self.fast_demo:
                if not hasattr(self, '_demo_probe'):
                    self._demo_probe=mujoco.MjData(m)
                probe=self._demo_probe
                mujoco.mj_resetData(m, probe)
            else:
                probe=mujoco.MjData(m)
            probe.qpos[:]=data.qpos
            valid=True
            # 五点非线性运动学复核，不把线性化终点误差当作实际位置误差。
            for fraction in np.linspace(0,1,5):
                q,vel,_=plan.reference(plan.observation_time+duration*fraction)
                if min(np.r_[q-ck.lower,ck.upper-q])<0 or max(abs(vel))>self.planning_speed_limit+.0002:
                    valid=False;break
                probe.qpos[ck.qadr]=q
                mujoco.mj_forward(m,probe)
                if any(ck.object not in m.geom_bodyid[[c.geom1,c.geom2]] and c.dist<-.001 for c in probe.contact):
                    valid=False;break
            if not valid:
                if candidate_counts is not None:
                    candidate_counts['nonlinear_path'] += 1
                continue
            end=probe.body(ck.palm)
            actual=end.xpos+end.xmat.reshape(3,3)@ck.local_capture
            planned_end = point if not _relaxed else point-b_pos+a_pos@x
            if np.linalg.norm(actual-planned_end)>.012:
                if candidate_counts is not None:
                    candidate_counts['nonlinear_endpoint'] += 1
                continue
            if terminal_velocity is not None:
                end_jac = np.empty_like(jp)
                mujoco.mj_jac(m, probe, end_jac, None, actual, ck.palm)
                _, endpoint_v, _ = plan.reference(plan.intercept_time)
                if np.linalg.norm(end_jac[:,ck.dofs]@endpoint_v-terminal_velocity)>.030:
                    continue
            if speed_request is not None:
                end_jac = np.empty_like(jp)
                mujoco.mj_jac(m, probe, end_jac, None, actual, ck.palm)
                _, endpoint_v, _ = plan.reference(plan.intercept_time)
                achievable = float((incoming / incoming_speed) @ end_jac[:, ck.dofs] @ endpoint_v)
                if abs(achievable - requested) > .025:
                    continue
                plan.predicted_match = achievable / incoming_speed
            solved+=1
            if candidate_counts is not None:
                candidate_counts['feasible_candidates'] += 1
            score=sum(w*float(np.sum((a@x-b)**2)) for a,b,w in weights)+.002*float(x@x)+.1*duration
            if self.velocity_selection is not None:
                # Use the Jacobian at this candidate's checked nonlinear end pose.
                mujoco.mj_jac(m, probe, terminal_jac, None, actual, ck.palm)
                hand_velocity = terminal_jac[:, ck.dofs] @ end_v
                normal = end.xmat.reshape(3, 3)[:, 2]
                stop_q = end_q + .5 * self.follow_through.duration(end_v) * end_v
                stop_margin = float(np.min([end_q-ck.lower, ck.upper-end_q, stop_q-ck.lower, ck.upper-stop_q]))
                plan.stop_margin = stop_margin
                plan.predicted_match = float(hand_velocity @ incoming / incoming_speed**2)
                plan.predicted_normal_speed = float(normal @ (incoming - hand_velocity))
                score = self.velocity_selection.score(
                    incoming, hand_velocity, normal, actual-point, stop_margin)
            if shortlist is not None:
                shortlist.append((score, plan))
            if score<best_score:
                best_score=score;best=plan;self.last_solution=x.copy()
        if shortlist is not None and len(shortlist) >= 2:
            shortlist.sort(key=lambda item: item[0])
            selected = self.contact_selector.choose(data, now, shortlist[0][1], shortlist[1][1],
                                                    start+self.period)
            if selected is not best:
                best = selected
                self.last_solution = np.concatenate((best.first,best.second))
        return best,dict(wall_s=time.perf_counter()-start,feasible_candidates=solved)


def braking_reference(model,data,now):
    """接触后保留当前运动状态，限幅减速，再保持该关节位置。"""
    q=np.array([data.joint(f"joint{i}").qpos[0] for i in range(1,8)])
    v=np.array([data.joint(f"joint{i}").qvel[0] for i in range(1,8)])
    duration=max(.2,float(max(abs(v)))/4.)
    a=-v/duration
    palm=data.body("hand/palm_lower")
    return AccelerationReference(now,now+duration,palm.xpos.copy(),palm.xmat.reshape(3,3).copy(),q,v,a,a)
