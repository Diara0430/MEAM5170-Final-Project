"""Compare an experimental OSQP workspace with fresh solves on captured states.

Instrumentation is offline and changes runtime, so it is not a latency benchmark.
"""
import argparse
import copy
import linecache
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from controllers.catching_mpc import CatchingMPC
from controllers.rolling_reuse import ExperimentalRollingReuse
from controllers.checked_reuse import ExperimentalCheckedReuse
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from experiments.rolling_profile import collect, plan_signature
from experiments.solver_snapshot_audit import signature, state_signature
from scene_setup.scene import build_scene


def run(model, snap, cls):
    planner = cls(model, snap['state'], snap['match'],
        acceleration_limit=snap['acceleration_limit'], follow_through=copy.deepcopy(snap['follow_through']),
        approach=copy.deepcopy(snap['approach']), planning_speed_limit=snap['speed_limit'],
        orientation_tolerance=snap['orientation_tolerance'])
    planner.orientation = snap['orientation'].copy()
    planner.last_solution = copy.deepcopy(snap['last_solution'])
    setup = planner._setup_qp_solver
    records = []
    def instrument(**kw):
        duration = float(sys._getframe(1).f_locals['duration'])
        rec = dict(duration=duration, qp_hash=signature(kw['P'], kw['q'], kw['A'], kw['l'], kw['u']), accepted=0)
        records.append(rec)
        solver = setup(**kw)
        class Proxy:
            def warm_start(self, *args, **kwargs):
                return solver.warm_start(*args, **kwargs)
            def solve(self, *args, **kwargs):
                result = solver.solve(*args, **kwargs)
                info = result.info
                rec.update(status=int(info.status_val), iterations=int(info.iter),
                           primal=float(info.prim_res), dual=float(info.dual_res),
                           x=None if result.x is None else np.array(result.x, copy=True))
                if rec['x'] is not None and np.isfinite(rec['x']).all():
                    ax = kw['A'] @ rec['x']
                    rec['violation'] = float(max(0., np.max(kw['l']-ax), np.max(ax-kw['u'])))
                else:
                    rec['violation'] = float('nan')
                return result
        return Proxy()
    def trace(frame, event, arg):
        if event == 'line' and frame.f_code is CatchingMPC.solve.__code__:
            if linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip() == 'solved+=1':
                if not records or abs(records[-1]['duration']-frame.f_locals['duration']) > 1e-9:
                    raise AssertionError('Candidate trace is inconsistent')
                records[-1]['accepted'] = 1
        return trace
    before = state_signature(snap['state']); old = sys.gettrace()
    try:
        with patch.object(planner, '_setup_qp_solver', instrument):
            sys.settrace(trace)
            plan, info = planner.solve(snap['state'], snap['p'], snap['v'], snap['now'], snap['previous'],
                                       durations=snap['durations'], **snap['kwargs'])
    finally:
        sys.settrace(old)
    if state_signature(snap['state']) != before:
        raise AssertionError('Captured simulation state was modified')
    return plan_signature(plan), info['feasible_candidates'], records, planner


def plan_equal(a, b):
    return (a is None and b is None) or (a is not None and b is not None and np.allclose(a, b, atol=1e-7, rtol=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--cases', nargs='+', type=int, required=True)
    p.add_argument('--profiles', nargs='+', choices=['normal', 'noisy'], default=['normal', 'noisy'])
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--checked', action='store_true', help='Use the isolated checked-update prototype')
    args = p.parse_args()
    model = build_scene('box'); center = capture_center(initial(model)); snapshots = []; runs = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for case, pos, vel, *_ in throws(center, model.opt.gravity, seed):
            if case not in args.cases: continue
            for profile in args.profiles:
                result, states = collect(model, seed, case, pos, vel, profile)
                runs.append(dict(seed=seed, case=case, profile=profile, snapshots=len(states),
                                 accepted=result['accepted'], held=result['held']))
                snapshots.extend((seed, case, profile, i, s) for i, s in enumerate(states))
                print('Captured', seed, case, profile, len(states), flush=True)
    rows = []; candidates = []
    for seed, case, profile, i, snap in snapshots:
        a, af, ar, _ = run(model, snap, CatchingMPC)
        cls = ExperimentalCheckedReuse if args.checked else ExperimentalRollingReuse
        b, bf, br, experimental = run(model, snap, cls)
        identity = dict(seed=seed, case=case, profile=profile, snapshot=i, time_s=snap['now'])
        matched = len(ar) == len(br)
        for j in range(max(len(ar), len(br))):
            x = ar[j] if j < len(ar) else None; y = br[j] if j < len(br) else None
            row = dict(**identity, candidate=j, paired=int(x is not None and y is not None))
            if x is not None and y is not None:
                both_solved = x['status'] == 1 and y['status'] == 1
                delta = float(np.max(np.abs(x['x']-y['x']))) if both_solved else float('nan')
                row.update(duration=x['duration'], same_duration=int(abs(x['duration']-y['duration']) < 1e-12),
                           same_qp=int(x['qp_hash'] == y['qp_hash']), fresh_status=x['status'], reuse_status=y['status'],
                           fresh_accepted=x['accepted'], reuse_accepted=y['accepted'], max_x_delta=delta,
                           fresh_violation=x['violation'], reuse_violation=y['violation'],
                           fresh_primal=x['primal'], reuse_primal=y['primal'], fresh_dual=x['dual'], reuse_dual=y['dual'],
                           fresh_iterations=x['iterations'], reuse_iterations=y['iterations'])
                matched &= bool(row['same_duration'] and row['same_qp'] and x['status'] == y['status'] and
                                x['accepted'] == y['accepted'] and (not both_solved or delta <= 1e-6))
            candidates.append(row)
        live = plan_equal(a, snap['live_plan']) and af == snap['live_feasible']
        same = plan_equal(a, b) and af == bf
        both_plans = a is not None and b is not None
        target_same = (a is None and b is None) or (both_plans and np.allclose(a[1:5], b[1:5], atol=1e-7, rtol=0))
        plan_delta = float(np.max(np.abs(a-b))) if both_plans else float('nan')
        rows.append(dict(**identity, candidates_fresh=len(ar), candidates_reuse=len(br), fresh_feasible=af,
                         reuse_feasible=bf, fresh_matches_captured=int(live), same_selected_plan=int(same),
                         same_target=int(target_same), max_plan_delta=plan_delta,
                         candidate_agreement=int(matched), cache_hits=experimental.workspace.hits,
                         cache_misses=experimental.workspace.misses,
                         update_fallbacks=getattr(experimental.workspace, 'fallbacks', 0),
                         last_fallback=getattr(experimental.workspace, 'last_fallback', None)))
    save(args.output_dir/'runs.csv', runs); save(args.output_dir/'snapshots.csv', rows)
    if candidates: save(args.output_dir/'candidates.csv', candidates)
    print('Snapshots', len(rows), 'captured match', sum(r['fresh_matches_captured'] for r in rows),
          'selected match', sum(r['same_selected_plan'] for r in rows),
          'candidate match', sum(r['candidate_agreement'] for r in rows), flush=True)


if __name__ == '__main__': main()
