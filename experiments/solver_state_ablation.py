"""Offline QP replay: distinguish workspace history from an identical-data update.

This replay does not assess nonlinear trajectory validity or real-time performance.
"""
import argparse
import copy
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import osqp
from controllers.catching_mpc import CatchingMPC
from controllers.checked_reuse import CheckedWorkspace
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from experiments.rolling_profile import collect, plan_signature
from experiments.rolling_reuse_audit import plan_equal
from experiments.solver_snapshot_audit import state_signature
from scene_setup.scene import build_scene


def capture_qps(model, snap):
    """Capture QP data and actual primal warm start without changing planner output."""
    planner = CatchingMPC(model, snap['state'], snap['match'],
        acceleration_limit=snap['acceleration_limit'], follow_through=copy.deepcopy(snap['follow_through']),
        approach=copy.deepcopy(snap['approach']), planning_speed_limit=snap['speed_limit'],
        orientation_tolerance=snap['orientation_tolerance'])
    planner.orientation = snap['orientation'].copy(); planner.last_solution = copy.deepcopy(snap['last_solution'])
    setup = planner._setup_qp_solver; records = []
    def instrument(**kw):
        duration = float(sys._getframe(1).f_locals['duration'])
        problem = {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in kw.items()}
        record = dict(duration=duration, problem=problem, warm=None)
        records.append(record); solver = setup(**kw)
        class Proxy:
            def warm_start(self, *args, **kwargs):
                x = kwargs.get('x', args[0] if args else None)
                y = kwargs.get('y', args[1] if len(args)>1 else None)
                if y is not None: raise AssertionError('Unexpected dual warm start')
                record['warm'] = None if x is None else np.array(x, copy=True)
                return solver.warm_start(*args, **kwargs)
            def solve(self, *args, **kwargs):
                result = solver.solve(*args, **kwargs)
                record['captured_status'] = int(result.info.status_val)
                record['captured_x'] = None if result.x is None else np.array(result.x, copy=True)
                return result
        return Proxy()
    before = state_signature(snap['state'])
    with patch.object(planner, '_setup_qp_solver', instrument):
        plan, info = planner.solve(snap['state'], snap['p'], snap['v'], snap['now'], snap['previous'],
            durations=snap['durations'], **snap['kwargs'])
    if state_signature(snap['state']) != before: raise AssertionError('Captured simulation state changed')
    matches = plan_equal(plan_signature(plan), snap['live_plan']) and info['feasible_candidates']==snap['live_feasible']
    return records, matches


def solve_problem(solver, record, warm):
    if warm and record['warm'] is not None:
        status = solver.warm_start(x=record['warm'])
        if status != 0: raise RuntimeError(f'warm start error {status}')
    result = solver.solve()
    return dict(status=int(result.info.status_val), iterations=int(result.info.iter),
        primal=float(result.info.prim_res), dual=float(result.info.dual_res),
        x=None if result.x is None else np.array(result.x, copy=True))


def fresh(record, warm):
    solver = osqp.OSQP(); solver.setup(**record['problem'])
    return solve_problem(solver, record, warm)


def compare(a, b):
    if a['status']==b['status']==1:
        return float(np.max(np.abs(a['x']-b['x'])))
    return float('nan')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--cases', nargs='+', type=int, required=True)
    p.add_argument('--profiles', nargs='+', choices=['normal','noisy'], default=['normal','noisy'])
    p.add_argument('--output-dir', type=Path, required=True)
    args=p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    model=build_scene('box'); center=capture_center(initial(model)); states=[]; runs=[]
    for seed in args.seeds:
        for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
            if case not in args.cases: continue
            for profile in args.profiles:
                result,snaps=collect(model,seed,case,pos,vel,profile)
                states.extend((seed,case,profile,i,s) for i,s in enumerate(snaps))
                runs.append(dict(seed=seed,case=case,profile=profile,snapshots=len(snaps),
                                 accepted=result['accepted'],held=result['held']))
                print('Captured',seed,case,profile,len(snaps),flush=True)
    rows=[]; snapshots=[]
    for seed,case,profile,i,snap in states:
        records,live_match=capture_qps(model,snap)
        identity=dict(seed=seed,case=case,profile=profile,snapshot=i,time_s=snap['now'])
        snapshots.append(dict(**identity,live_match=int(live_match),candidates=len(records)))
        for warm in (True,False):
            history=CheckedWorkspace()
            for j,rec in enumerate(records):
                # A: fresh target; B: new target workspace then update with exactly same target;
                # C: workspace updated from the preceding actual candidate in this snapshot.
                a=fresh(rec,warm)
                same=CheckedWorkspace(); same.setup(**rec['problem'])
                b=solve_problem(same.setup(**rec['problem']),rec,warm)
                c=solve_problem(history.setup(**rec['problem']),rec,warm)
                if same.fallbacks or history.fallbacks:
                    raise RuntimeError('Unexpected checked-update fallback in controlled comparison')
                original=rec['captured_x']
                capture_delta=(float(np.max(np.abs(a['x']-original))) if warm and a['status']==rec['captured_status']==1 else float('nan'))
                rows.append(dict(**identity,candidate=j,duration=rec['duration'],warm_mode='recorded' if warm else 'zero',
                    recorded_warm=int(rec['warm'] is not None),fresh_status=a['status'],same_status=b['status'],
                    history_status=c['status'],captured_status=rec['captured_status'],capture_delta=capture_delta,
                    same_delta=compare(a,b),history_delta=compare(a,c),fresh_iterations=a['iterations'],
                    same_iterations=b['iterations'],history_iterations=c['iterations'],fresh_primal=a['primal'],
                    same_primal=b['primal'],history_primal=c['primal'],fresh_dual=a['dual'],same_dual=b['dual'],
                    history_dual=c['dual'],history_cache_hits=history.hits))
    save(args.output_dir/'runs.csv',runs);save(args.output_dir/'snapshots.csv',snapshots)
    if rows: save(args.output_dir/'candidates.csv',rows)
    print('states',len(snapshots),'captured match',sum(r['live_match'] for r in snapshots),
          'paired candidate rows',len(rows),flush=True)


if __name__=='__main__': main()
