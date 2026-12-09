"""Record full-horizon, first-contact-matched cuboid hold diagnostics."""
import argparse
import csv
import json
from importlib import metadata
from pathlib import Path
import platform
import sys


def save(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=21042);p.add_argument('--case',type=int,choices=range(8),default=0)
    p.add_argument('--captures',type=int,default=3);p.add_argument('--timing',choices=('measured','fixed'),default='measured')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if a.seed<0 or not 1<=a.captures<=10:p.error('Use a nonnegative seed and 1–10 captures')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    from controllers import timing
    from experiments import matched_contact_audit, phase_loss_audit
    from experiments.intercept_tracking import initial
    from experiments.observed_long_arc import capture_center,throws
    from scene_setup.scene import build_scene
    timing.set_mode(a.timing)
    info=dict(seed=a.seed,case=a.case,captures=a.captures,profile='normal',timing=a.timing,
              python=sys.version,platform=platform.platform(),
              packages={n:metadata.version(n) for n in ('numpy','scipy','mujoco','osqp')},
              note='Diagnostic instrumentation may affect measured deadlines; pre-contact matching does not freeze all internal state.')
    (a.output_dir/'metadata.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    model=build_scene('box');center=capture_center(initial(model))
    case,pos,vel,*_=next(x for x in throws(center,model.opt.gravity,a.seed) if x[0]==a.case)
    captures=[];trials=[];policies=('original','original_repeat','shadow','active')
    for attempt in range(1,a.captures+1):
        base,capture,_=matched_contact_audit.run_one(model,a.seed,case,pos,vel,'normal',1.)
        eligible=bool(base['accepted'] and capture['first_contact'] is not None)
        captures.append(dict(capture=attempt,accepted=base['accepted'],contact_s=base['first_contact_s'],held=base['held'],eligible=int(eligible)))
        save(a.output_dir/'captures.csv',captures)
        if not eligible:
            print(f'Capture {attempt}: ineligible, accepted={base["accepted"]}, contact={base["first_contact_s"]}',flush=True);continue
        folder=a.output_dir/f'capture_{attempt}';folder.mkdir()
        shift=(attempt+a.seed+a.case)%len(policies)
        for policy in policies[shift:]+policies[:shift]:
            row,digits,motion,joints=phase_loss_audit.run_branch(model,a.seed,case,pos,vel,'normal',policy,capture,observation_s=2.3)
            if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or row['first_contact_s']!=base['first_contact_s'] or not row['accepted']:
                raise AssertionError(f'Contact state mismatch: {attempt}/{policy}')
            row.update(capture=attempt,policy=policy)
            trials.append(row)
            save(folder/f'{policy}_digits.csv',digits);save(folder/f'{policy}_tangential.csv',motion);save(folder/f'{policy}_joints.csv',joints)
            save(a.output_dir/'trials.csv',trials)
            print(f'Capture {attempt} {policy}: held={row["held"]}, qualified={row["qualified"]}, drift={row["drift_mm"]:.2f} mm, misses={row["deadline_misses"]}',flush=True)
    print(f'Completed {len(captures)} captures and {len(trials)} branches',flush=True)


if __name__=='__main__':main()
