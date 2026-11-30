"""Offline, paired OSQP scaling ablation on captured rolling MPC inputs.

Turning scaling off changes both solvers; it is a diagnostic, not a fix or
an assessment of real-time control performance.
"""
import argparse
from pathlib import Path
import numpy as np
from controllers.catching_mpc import CatchingMPC
from controllers.rolling_reuse import ExperimentalRollingReuse
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from experiments.rolling_profile import collect
from experiments.rolling_reuse_audit import run, plan_equal
from scene_setup.scene import build_scene


class FreshUnscaled(CatchingMPC):
    def _setup_qp_solver(self, *args, **kwargs):
        kwargs['scaling'] = 0
        return super()._setup_qp_solver(*args, **kwargs)


class ReuseUnscaled(ExperimentalRollingReuse):
    def _setup_qp_solver(self, *args, **kwargs):
        kwargs['scaling'] = 0
        return super()._setup_qp_solver(*args, **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--cases', nargs='+', type=int, required=True)
    p.add_argument('--profiles', nargs='+', choices=['normal', 'noisy'], default=['normal', 'noisy'])
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    model = build_scene('box'); center = capture_center(initial(model)); states = []; runs = []
    for seed in args.seeds:
        for case, pos, vel, *_ in throws(center, model.opt.gravity, seed):
            if case not in args.cases: continue
            for profile in args.profiles:
                result, snaps = collect(model, seed, case, pos, vel, profile)
                runs.append(dict(seed=seed, case=case, profile=profile, snapshots=len(snaps),
                                 accepted=result['accepted'], held=result['held']))
                states.extend((seed, case, profile, i, s) for i, s in enumerate(snaps))
                print('Captured', seed, case, profile, len(snaps), flush=True)
    rows = []; candidates = []
    for seed, case, profile, i, snap in states:
        identity = dict(seed=seed, case=case, profile=profile, snapshot=i, time_s=snap['now'])
        default_fresh = None
        for mode, fresh_cls, reuse_cls in [('default', CatchingMPC, ExperimentalRollingReuse),
                                           ('unscaled', FreshUnscaled, ReuseUnscaled)]:
            a, af, ar, _ = run(model, snap, fresh_cls)
            b, bf, br, workspace = run(model, snap, reuse_cls)
            if mode == 'default': default_fresh = (a, af)
            # A length difference is a diagnostic result; missing candidates remain explicit.
            agree = len(ar) == len(br)
            for j in range(max(len(ar), len(br))):
                x = ar[j] if j < len(ar) else None; y = br[j] if j < len(br) else None
                r = dict(**identity, mode=mode, candidate=j, paired=int(x is not None and y is not None))
                if x is not None and y is not None:
                    solved = x['status'] == y['status'] == 1
                    delta = float(np.max(np.abs(x['x']-y['x']))) if solved else float('nan')
                    r.update(duration=x['duration'], same_duration=int(abs(x['duration']-y['duration'])<1e-12),
                        same_qp=int(x['qp_hash']==y['qp_hash']), fresh_status=x['status'], reuse_status=y['status'],
                        fresh_accepted=x['accepted'], reuse_accepted=y['accepted'], max_x_delta=delta,
                        fresh_violation=x['violation'], reuse_violation=y['violation'],
                        fresh_primal=x['primal'], reuse_primal=y['primal'], fresh_dual=x['dual'], reuse_dual=y['dual'],
                        fresh_iterations=x['iterations'], reuse_iterations=y['iterations'])
                    agree &= bool(r['same_duration'] and r['same_qp'] and x['status']==y['status'] and
                                  x['accepted']==y['accepted'] and (not solved or delta<=1e-6))
                candidates.append(r)
            both = a is not None and b is not None
            target = (a is None and b is None) or (both and np.allclose(a[1:5], b[1:5], atol=1e-7, rtol=0))
            rows.append(dict(**identity, mode=mode, fresh_count=len(ar), reuse_count=len(br),
                fresh_feasible=af, reuse_feasible=bf, same_plan=int(plan_equal(a,b) and af==bf),
                same_target=int(target), plan_delta=float(np.max(np.abs(a-b))) if both else float('nan'),
                candidate_agreement=int(agree), hits=workspace.workspace.hits, misses=workspace.workspace.misses,
                fresh_matches_default=int(plan_equal(a,default_fresh[0]) and af==default_fresh[1]),
                fresh_matches_original=int(plan_equal(a,snap['live_plan']) and af==snap['live_feasible'])))
    save(args.output_dir/'runs.csv', runs); save(args.output_dir/'snapshots.csv', rows)
    if candidates: save(args.output_dir/'candidates.csv', candidates)
    for mode in ('default','unscaled'):
        subset=[r for r in rows if r['mode']==mode]
        print(mode, 'states',len(subset),'same plans',sum(r['same_plan'] for r in subset),
              'candidate agreement',sum(r['candidate_agreement'] for r in subset),flush=True)


if __name__ == '__main__': main()
