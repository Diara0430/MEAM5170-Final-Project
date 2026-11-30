"""Controlled identical-data OSQP update order replay; offline diagnostics only."""
import argparse
from pathlib import Path
import numpy as np
import osqp
from scipy import sparse
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from experiments.rolling_profile import collect
from experiments.solver_state_ablation import capture_qps, fresh, solve_problem, compare
from scene_setup.scene import build_scene


def identical_update(rec, mode):
    data=rec['problem']; solver=osqp.OSQP(); solver.setup(**data)
    P=data['P']; P=sparse.triu(P,format='csc') if sparse.tril(P,-1).data.size else P.tocsc(copy=True)
    A=data['A'].tocsc(copy=True); P.sort_indices(); A.sort_indices()
    infinity=solver.constant('OSQP_INFTY')
    def matrix():
        status=solver._solver.update_data_mat(P_x=P.data,P_i=None,A_x=A.data,A_i=None)
        if status!=0: raise RuntimeError(f'matrix update failed {status}')
    def vector():
        status=solver._solver.update_data_vec(q=data['q'],l=np.maximum(data['l'],-infinity),u=np.minimum(data['u'],infinity))
        if status!=0: raise RuntimeError(f'vector update failed {status}')
    for update in {'reset_only':(), 'matrix_only':(matrix,), 'vector_only':(vector,),
                   'vector_matrix':(vector,matrix), 'matrix_vector':(matrix,vector)}[mode]: update()
    solver.update_settings(rho=.1)
    if solver.warm_start(x=np.zeros(P.shape[0]),y=np.zeros(A.shape[0]))!=0:
        raise RuntimeError('warm reset failed')
    return solve_problem(solver,rec,True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--profiles',nargs='+',choices=['normal','noisy'],default=['normal','noisy'])
    p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
    if osqp.__version__!='1.1.3': raise RuntimeError('Private API is only tested with OSQP 1.1.3')
    args.output_dir.mkdir(parents=True,exist_ok=True);model=build_scene('box');center=capture_center(initial(model))
    snapshots=[]
    for seed in args.seeds:
        for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
            if case not in args.cases: continue
            for profile in args.profiles:
                _,snaps=collect(model,seed,case,pos,vel,profile)
                snapshots.extend((seed,case,profile,i,s) for i,s in enumerate(snaps))
                print('Captured',seed,case,profile,len(snaps),flush=True)
    rows=[]
    for seed,case,profile,i,snap in snapshots:
        records,matched=capture_qps(model,snap)
        if not matched: raise AssertionError('Fresh capture did not reproduce original plan')
        for j,rec in enumerate(records):
            a=fresh(rec,True)
            for mode in ('reset_only','matrix_only','vector_only','vector_matrix','matrix_vector'):
                b=identical_update(rec,mode)
                rows.append(dict(seed=seed,case=case,profile=profile,snapshot=i,time_s=snap['now'],candidate=j,
                    mode=mode,fresh_status=a['status'],update_status=b['status'],delta=compare(a,b),
                    fresh_iterations=a['iterations'],update_iterations=b['iterations'],
                    fresh_primal=a['primal'],update_primal=b['primal'],fresh_dual=a['dual'],update_dual=b['dual']))
    if rows:save(args.output_dir/'candidates.csv',rows)
    print('states',len(snapshots),'rows',len(rows),flush=True)


if __name__=='__main__':main()
