"""Audit rolling-MPC QP matrix patterns and exact equality within captured states."""
import argparse
import copy
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np

from controllers.catching_mpc import CatchingMPC
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from experiments.proximal_cushion_study import save
from experiments.rolling_profile import collect,plan_signature
from scene_setup.scene import build_scene


def digest(*arrays):
    h=hashlib.sha256()
    for value in arrays:
        data=np.ascontiguousarray(value)
        # dtype 和 shape 纳入签名，避免不同数组拼接后字节相同。
        h.update(str(data.dtype).encode());h.update(str(data.shape).encode());h.update(data.tobytes())
    return h.hexdigest()


def inspect_snapshot(model,snapshot):
    state=snapshot['state'];before=np.r_[state.qpos,state.qvel,state.ctrl,state.qacc_warmstart].copy()
    planner=CatchingMPC(model,snapshot['state'],snapshot['match'],acceleration_limit=snapshot['acceleration_limit'],
        follow_through=copy.deepcopy(snapshot['follow_through']),approach=copy.deepcopy(snapshot['approach']),
        planning_speed_limit=snapshot['speed_limit'],orientation_tolerance=snapshot['orientation_tolerance'])
    planner.orientation=snapshot['orientation'].copy()
    planner.last_solution=None if snapshot['last_solution'] is None else snapshot['last_solution'].copy()
    records=[];real_setup=planner._setup_qp_solver
    def setup(*args,**kwargs):
        P,A,q=kwargs['P'],kwargs['A'],kwargs['q']
        pattern=digest(np.asarray(P.shape),P.indptr,P.indices,np.asarray(A.shape),A.indptr,A.indices)
        exact=digest(np.asarray(P.shape),P.indptr,P.indices,P.data,q,np.asarray(A.shape),A.indptr,A.indices,A.data)
        records.append(dict(candidate=len(records),pattern_hash=pattern,matrix_objective_hash=exact,
                            p_nnz=int(P.nnz),a_nnz=int(A.nnz),constraint_rows=A.shape[0]))
        return real_setup(*args,**kwargs)
    with patch.object(planner,'_setup_qp_solver',setup):
        plan,info=planner.solve(snapshot['state'],snapshot['p'],snapshot['v'],snapshot['now'],snapshot['previous'],
                                durations=snapshot['durations'],**snapshot['kwargs'])
    if not np.array_equal(before,np.r_[state.qpos,state.qvel,state.ctrl,state.qacc_warmstart]):
        raise AssertionError('Pattern audit changed captured state')
    expected=snapshot['live_plan'];actual=plan_signature(plan)
    same=(expected is None and actual is None) or (expected is not None and actual is not None and
                                                   np.allclose(expected,actual,rtol=0.,atol=1e-7))
    same=bool(same and info['feasible_candidates']==snapshot['live_feasible'])
    seen_pattern=set();seen_exact=set()
    for r in records:
        r['pattern_seen_before']=int(r['pattern_hash'] in seen_pattern)
        r['matrix_objective_seen_before']=int(r['matrix_objective_hash'] in seen_exact)
        seen_pattern.add(r['pattern_hash']);seen_exact.add(r['matrix_objective_hash'])
    return same,records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
    if any(c not in range(8) for c in a.cases) or any(len(set(x))!=len(x) for x in (a.seeds,a.cases,a.profiles)):
        p.error('Unique seeds, cases 0-7 and profiles required')
    m=build_scene('box');center=capture_center(initial(m));runs=[];snapshots=[];records=[]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,m.opt.gravity,seed):
            if case not in a.cases:continue
            for profile in a.profiles:
                result,captured=collect(m,seed,case,pos,vel,profile)
                runs.append(dict(seed=seed,case=case,profile=profile,accepted=result['accepted'],snapshots=len(captured)))
                snapshots.extend((seed,case,profile,i,s) for i,s in enumerate(captured))
                print(seed,case,profile,'captured',len(captured),flush=True)
    for seed,case,profile,i,snapshot in snapshots:
        same,items=inspect_snapshot(m,snapshot)
        records.extend(dict(seed=seed,case=case,profile=profile,snapshot=i,time_s=snapshot['now'],
                            identical_plan=int(same),**r) for r in items)
    save(a.output_dir/'runs.csv',runs);save(a.output_dir/'patterns.csv',records)
    matched=[r for r in records if r['identical_plan']]
    print('QP instances:',len(records),'matched instances:',len(matched),
          'repeated sparse patterns:',sum(r['pattern_seen_before'] for r in matched),
          'exact matrix/objective repeats:',sum(r['matrix_objective_seen_before'] for r in matched),flush=True)


if __name__=='__main__':main()
