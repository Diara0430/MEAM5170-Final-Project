"""Post-catch MuJoCo friction-solver sensitivity from matched hold states.

Diagnostic only: changes numerical contact behavior, not the hand controller.
"""
import argparse,csv,json,platform,sys
from importlib import metadata
from pathlib import Path
from unittest.mock import patch
import numpy as np

STATE=('qpos','qvel','act','ctrl','qacc_warmstart','qfrc_applied','xfrc_applied')


def save(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[21042,21045]);p.add_argument('--cases',nargs='+',type=int,default=[1])
    p.add_argument('--noslip-values',nargs='+',type=int,default=[5,20],help='Positive iteration counts to test after the hold snapshot')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if any(x<0 for x in a.seeds) or any(x not in range(8) for x in a.cases) or len(set(a.seeds))!=len(a.seeds) or len(set(a.cases))!=len(a.cases):
        p.error('Unique nonnegative seeds and cases 0–7 required')
    if any(x<1 or x>100 for x in a.noslip_values) or len(set(a.noslip_values))!=len(a.noslip_values):
        p.error('Use unique NoSlip iteration counts between 1 and 100')
    variants=(('baseline',0),('baseline_repeat',0))+tuple((f'noslip_{n}',n) for n in a.noslip_values)
    a.output_dir.mkdir(parents=True,exist_ok=False)
    from controllers import timing
    from experiments import matched_contact_audit,phase_loss_audit
    from experiments.intercept_tracking import initial
    from experiments.observed_long_arc import capture_center,throws
    from scene_setup.scene import build_scene
    timing.set_mode('fixed')
    model=build_scene('box');center=capture_center(initial(model))
    info=dict(seeds=a.seeds,cases=a.cases,timing='fixed',intervention_s_after_contact=.3,
              original_noslip_iterations=int(model.opt.noslip_iterations),original_impratio=float(model.opt.impratio),
              variants=variants,python=sys.version,platform=platform.platform(),
              packages={n:metadata.version(n) for n in ('numpy','scipy','mujoco','osqp')},
              note='Solver post-processing is changed only after a matched snapshot; this is a model-sensitivity diagnostic, not a controller or hardware result.')
    if model.opt.noslip_iterations!=0:raise ValueError('Baseline model must use zero NoSlip iterations')
    (a.output_dir/'metadata.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    captures=[];rows=[]
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
            if case not in a.cases:continue
            base,capture,_=matched_contact_audit.run_one(model,seed,case,pos,vel,'normal',1.)
            eligible=bool(base['accepted'] and capture['first_contact'] is not None)
            captures.append(dict(seed=seed,case=case,accepted=base['accepted'],contact_s=base['first_contact_s'],held=base['held'],eligible=int(eligible)))
            save(a.output_dir/'captures.csv',captures)
            if not eligible:
                print(seed,case,'capture ineligible',flush=True);continue
            folder=a.output_dir/f'seed{seed}_case{case}';folder.mkdir()
            saved_baseline=None
            for name,iterations in variants:
                model.opt.noslip_iterations=0;record=matched_contact_audit.DigitAudit.record;snapshot={}
                def capture_and_switch(self,m,d,info,observer,tracker):
                    record(self,m,d,info,observer,tracker)
                    onset=info['first_contact_s']
                    if onset is None or snapshot or float(d.time)-onset < .3-1e-9:return
                    snapshot.update({key:np.asarray(getattr(d,key)).copy() for key in STATE})
                    snapshot['time']=np.asarray(float(d.time))
                    m.opt.noslip_iterations=iterations
                try:
                    with patch.object(matched_contact_audit.DigitAudit,'record',capture_and_switch):
                        row,digits,motion,joints=phase_loss_audit.run_branch(model,seed,case,pos,vel,'normal','original',capture,observation_s=2.3)
                finally:model.opt.noslip_iterations=0
                if not snapshot:raise RuntimeError(f'No hold snapshot for {seed}/{case}/{name}')
                if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or row['first_contact_s']!=base['first_contact_s']:
                    raise AssertionError('First-contact states differ')
                if saved_baseline is None:saved_baseline={k:v.copy() for k,v in snapshot.items()}
                diffs=[]
                for key,value in snapshot.items():
                    baseline=saved_baseline[key]
                    if value.shape!=baseline.shape:raise AssertionError(f'Snapshot shape mismatch {key}')
                    if not np.all(np.isfinite(value)) or not np.all(np.isfinite(baseline)):raise AssertionError(f'Non-finite snapshot {key}')
                    if value.size:diffs.append(float(np.max(np.abs(value-baseline))))
                diff=max(diffs,default=0.)
                if diff>1e-9:raise AssertionError(f'Pre-switch snapshot mismatch: {seed}/{case}/{name} {diff}')
                np.savez_compressed(folder/f'{name}_state.npz',**snapshot)
                row.update(capture=f'{seed}_{case}',policy=name,noslip_iterations=iterations,
                           intervention_time_s=float(snapshot['time']),intervention_state_max_abs_diff=diff)
                rows.append(row)
                for suffix,data in (('digits',digits),('tangential',motion),('joints',joints)):save(folder/f'{name}_{suffix}.csv',data)
                save(a.output_dir/'trials.csv',rows)
                print(f'{seed}/{case} {name}: held={row["held"]} qualified={row["qualified"]} drift={row["drift_mm"]:.2f} mm state_diff={diff:.2g}',flush=True)
    print(f'captures={len(captures)} eligible={sum(x["eligible"] for x in captures)} branches={len(rows)}',flush=True)

if __name__=='__main__':main()
