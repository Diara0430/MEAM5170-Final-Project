"""Compare selected reference-trajectory margins on paired captured MPC states.

Offline kinematic diagnostics only; not a closed-loop collision or retention test.
"""
import argparse
import copy
from pathlib import Path
import mujoco
import numpy as np
from controllers.catching_mpc import CatchingMPC
from controllers.checked_reuse import ExperimentalCheckedReuse
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from experiments.rolling_profile import collect, plan_signature
from experiments.rolling_reuse_audit import plan_equal
from experiments.solver_snapshot_audit import state_signature
from scene_setup.scene import build_scene


def solve_snapshot(model, snap, cls):
    planner = cls(model, snap['state'], snap['match'], acceleration_limit=snap['acceleration_limit'],
        follow_through=copy.deepcopy(snap['follow_through']), approach=copy.deepcopy(snap['approach']),
        planning_speed_limit=snap['speed_limit'], orientation_tolerance=snap['orientation_tolerance'])
    planner.orientation=snap['orientation'].copy(); planner.last_solution=copy.deepcopy(snap['last_solution'])
    before=state_signature(snap['state'])
    plan,info=planner.solve(snap['state'],snap['p'],snap['v'],snap['now'],snap['previous'],
                            durations=snap['durations'],**snap['kwargs'])
    if state_signature(snap['state'])!=before: raise AssertionError('Input simulation state changed')
    return planner,plan,info


def metrics(model,snap,planner,plan):
    if plan is None: return None
    ck=planner.checker; duration=plan.intercept_time-plan.observation_time
    # 101 个时间点检查关节位置与速度；21 个时间点用 MuJoCo 检查非物体接触。
    times=np.linspace(plan.observation_time,plan.intercept_time,101)
    refs=[plan.reference(t) for t in times]
    q=np.stack([r[0] for r in refs]);v=np.stack([r[1] for r in refs])
    margin=float(np.min(np.minimum(q-ck.lower,ck.upper-q)))
    speed_margin=float(planner.planning_speed_limit-np.max(np.abs(v)))
    probe=mujoco.MjData(model);probe.qpos[:]=snap['state'].qpos
    max_penetration=0.; contact_samples=0
    for t in np.linspace(plan.observation_time,plan.intercept_time,21):
        probe.qpos[ck.qadr]=plan.reference(t)[0];mujoco.mj_forward(model,probe)
        distances=[float(c.dist) for c in probe.contact if ck.object not in model.geom_bodyid[[c.geom1,c.geom2]]]
        if distances:
            contact_samples+=1;max_penetration=max(max_penetration,max(0.,-min(distances)))
    palm=probe.body(ck.palm);actual=palm.xpos+palm.xmat.reshape(3,3)@ck.local_capture
    return dict(joint_margin_rad=margin,speed_margin_rad_s=speed_margin,
                endpoint_error_m=float(np.linalg.norm(actual-plan.point)),
                max_sampled_penetration_m=max_penetration,contact_samples=contact_samples)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--profiles',nargs='+',choices=['normal','noisy'],default=['normal','noisy'])
    p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True);model=build_scene('box');center=capture_center(initial(model))
    states=[];runs=[]
    for seed in args.seeds:
        for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
            if case not in args.cases:continue
            for profile in args.profiles:
                result,snaps=collect(model,seed,case,pos,vel,profile)
                states.extend((seed,case,profile,i,s) for i,s in enumerate(snaps))
                runs.append(dict(seed=seed,case=case,profile=profile,snapshots=len(snaps),
                                 accepted=result['accepted'],held=result['held']))
                print('Captured',seed,case,profile,len(snaps),flush=True)
    rows=[]
    for seed,case,profile,i,snap in states:
        fresh,a,ai=solve_snapshot(model,snap,CatchingMPC)
        reuse,b,bi=solve_snapshot(model,snap,ExperimentalCheckedReuse)
        ma=metrics(model,snap,fresh,a); mb=metrics(model,snap,reuse,b)
        identity=dict(seed=seed,case=case,profile=profile,snapshot=i,time_s=snap['now'])
        row=dict(**identity,fresh_present=int(a is not None),reuse_present=int(b is not None),
                 fresh_feasible=ai['feasible_candidates'],reuse_feasible=bi['feasible_candidates'],
                 fresh_matches_capture=int(plan_equal(plan_signature(a),snap['live_plan']) and
                                           ai['feasible_candidates']==snap['live_feasible']),
                 same_plan=int(plan_equal(plan_signature(a),plan_signature(b)) and
                               ai['feasible_candidates']==bi['feasible_candidates']),
                 checked_hits=reuse.workspace.hits,checked_fallbacks=reuse.workspace.fallbacks)
        if a is not None and b is not None:
            row.update(target_delta_m=float(np.linalg.norm(a.point-b.point)),
                intercept_delta_s=abs(a.intercept_time-b.intercept_time),
                max_joint_reference_delta_rad=float(max(np.max(np.abs(a.reference(t)[0]-b.reference(t)[0]))
                    for t in np.linspace(a.observation_time,a.intercept_time,101))),
                **{f'fresh_{k}':v for k,v in ma.items()}, **{f'reuse_{k}':v for k,v in mb.items()})
        else:
            row.update(target_delta_m=None,intercept_delta_s=None,max_joint_reference_delta_rad=None,
                **{f'{prefix}_{k}':None for prefix in ('fresh','reuse') for k in
                   ('joint_margin_rad','speed_margin_rad_s','endpoint_error_m','max_sampled_penetration_m','contact_samples')})
        rows.append(row)
    save(args.output_dir/'runs.csv',runs);save(args.output_dir/'snapshots.csv',rows)
    print('states',len(rows),'fresh capture match',sum(r['fresh_matches_capture'] for r in rows),
          'both plans',sum(r['fresh_present'] and r['reuse_present'] for r in rows),
          'same plans',sum(r['same_plan'] for r in rows),flush=True)


if __name__=='__main__':main()
