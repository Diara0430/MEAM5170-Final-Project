"""Exploratory 1 ms vs 2 ms closed-loop timestep comparison.

Changes both physics and per-step control cadence; not a pure physics convergence test.
"""
import argparse,csv,json,platform,sys
from importlib import metadata
from pathlib import Path
import numpy as np


def save(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[21042,21045]);p.add_argument('--cases',nargs='+',type=int,default=[0,1]);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if any(x<0 for x in a.seeds) or any(x not in range(8) for x in a.cases) or len(set(a.seeds))!=len(a.seeds) or len(set(a.cases))!=len(a.cases):p.error('Use unique nonnegative seeds and unique cases 0–7')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    from controllers import timing
    from experiments import matched_contact_audit,phase_loss_audit,shape_catch
    from experiments.intercept_tracking import initial
    from experiments.observed_long_arc import capture_center,throws
    from scene_setup.scene import build_scene
    timing.set_mode('fixed')
    info=dict(seeds=a.seeds,cases=a.cases,timesteps_s=[.002,.001],timing='fixed',profile='normal',
              note='Full closed-loop runs change both simulation dt and the per-physics-step control cadence; first contact is matched only between repeats at the same dt.',
              python=sys.version,platform=platform.platform(),packages={x:metadata.version(x) for x in ('numpy','scipy','mujoco','osqp')})
    (a.output_dir/'metadata.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    captures=[];rows=[];fixtures=[];reference={}
    for dt in (.002,.001):
        model=build_scene('box');model.opt.timestep=dt;center=capture_center(initial(model))
        for seed in a.seeds:
            for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
                if case not in a.cases:continue
                quat,omega=shape_catch.box_launch(seed,case)
                key=(seed,case);launch=np.r_[pos,vel,quat,omega]
                if key not in reference:reference[key]=launch.copy()
                elif not np.allclose(reference[key],launch,rtol=0,atol=1e-12):raise AssertionError(f'Launch fixture mismatch {key}')
                fixtures.append(dict(seed=seed,case=case,dt_ms=1000*dt,**{f'launch_{i}':float(x) for i,x in enumerate(launch)}))
                save(a.output_dir/'fixtures.csv',fixtures)
                base,capture,_=matched_contact_audit.run_one(model,seed,case,pos,vel,'normal',1.)
                eligible=bool(base['accepted'] and capture['first_contact'] is not None)
                captures.append(dict(seed=seed,case=case,dt_ms=1000*dt,accepted=base['accepted'],contact_s=base['first_contact_s'],held=base['held'],eligible=int(eligible)))
                save(a.output_dir/'captures.csv',captures)
                if not eligible:print(f'{seed}/{case}/{1000*dt:g}ms ineligible',flush=True);continue
                folder=a.output_dir/f'seed{seed}_case{case}_dt{round(1000*dt)}';folder.mkdir()
                for policy in ('original','original_repeat'):
                    row,digits,motion,joints=phase_loss_audit.run_branch(model,seed,case,pos,vel,'normal',policy,capture,observation_s=2.3)
                    if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or row['first_contact_s']!=base['first_contact_s']:
                        raise AssertionError(f'Within-dt first contact mismatch {seed}/{case}/{dt}/{policy}')
                    row.update(capture=f'{seed}_{case}',policy=policy,dt_ms=1000*dt);rows.append(row)
                    for suffix,data in (('digits',digits),('tangential',motion),('joints',joints)):save(folder/f'{policy}_{suffix}.csv',data)
                    save(a.output_dir/'trials.csv',rows)
                    print(f'{seed}/{case} dt={1000*dt:g}ms {policy}: held={row["held"]} q={row["qualified"]} drift={row["drift_mm"]:.2f} mm diff={row["first_state_max_abs_diff"]}',flush=True)
    print(f'captures={len(captures)} eligible={sum(x["eligible"] for x in captures)} branches={len(rows)}',flush=True)

if __name__=='__main__':main()
