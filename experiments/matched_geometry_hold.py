"""Matched first-contact geometry-support experiment; diagnostic, not deployed."""
import argparse,csv,json,platform,sys
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

POLICIES=('original','original_repeat','geometry_shadow','geometry_active')


def save(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[21041,21042,21044,21045])
    p.add_argument('--cases',nargs='+',type=int,default=[0,1])
    p.add_argument('--timing',choices=('measured','fixed'),default='measured')
    p.add_argument('--audit-gate',action='store_true',help='Record selection gate reasons; adds computation')
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    if any(x<0 for x in args.seeds) or any(x not in range(8) for x in args.cases) or len(set(args.seeds))!=len(args.seeds) or len(set(args.cases))!=len(args.cases):
        p.error('Use unique nonnegative seeds and unique cases in 0–7')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    from controllers import timing
    from controllers.geometry_support_grasp import GeometrySupportGrasp
    from collections import Counter
    from experiments import matched_contact_audit,matched_proximal,phase_loss_audit
    from experiments.intercept_tracking import initial
    from experiments.observed_long_arc import capture_center,throws
    from scene_setup.scene import build_scene
    timing.set_mode(args.timing)
    class GateAuditedGeometry(GeometrySupportGrasp):
        def __init__(self,*values,**options):
            super().__init__(*values,**options);self.gate_counts=Counter()
        def command(self,model,data,elapsed):
            groups=set(self.touch_groups);point=self.contact_point
            opposed=self.opposed_streak*self.dt>=.006
            super().command(model,data,elapsed)
            if not .020<=elapsed<=.240:reason='outside_window'
            elif not groups:reason='no_loaded_contact'
            elif point is None:reason='ambiguous_normal'
            elif opposed:reason='opposing_normals'
            elif self.selected is None:reason='no_digit_selected'
            else:reason='selected'
            self.gate_counts[reason]+=1
    info=dict(seeds=args.seeds,cases=args.cases,profile='normal',timing=args.timing,
              policies=POLICIES,audit_gate=args.audit_gate,python=sys.version,platform=platform.platform(),
              packages={x:metadata.version(x) for x in ('numpy','scipy','mujoco','osqp')},
              note='Diagnostic geometry support; pre-contact capture matched; post-contact deadline decisions live. Instrumentation affects runtime.')
    (args.output_dir/'metadata.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    model=build_scene('box');center=capture_center(initial(model));captures=[];trials=[]
    for seed in args.seeds:
        for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
            if case not in args.cases:continue
            base,capture,_=matched_contact_audit.run_one(model,seed,case,pos,vel,'normal',1.)
            eligible=bool(base['accepted'] and capture['first_contact'] is not None)
            captures.append(dict(seed=seed,case=case,accepted=base['accepted'],contact_s=base['first_contact_s'],held=base['held'],eligible=int(eligible)))
            save(args.output_dir/'captures.csv',captures)
            if not eligible:
                print(f'{seed}/{case}: ineligible accepted={base["accepted"]} contact={base["first_contact_s"]}',flush=True);continue
            folder=args.output_dir/f'seed{seed}_case{case}';folder.mkdir()
            shift=(seed+case)%len(POLICIES)
            for policy in POLICIES[shift:]+POLICIES[:shift]:
                hand=[]
                def factory(m,h,*,scale):
                    if scale!=1.:raise ValueError('Geometry study requires nominal angle')
                    hand_type=GateAuditedGeometry if args.audit_gate else GeometrySupportGrasp
                    instance=hand_type(m,h,shadow=policy=='geometry_shadow');hand.append(instance);return instance
                def simulate():
                    return phase_loss_audit.run_branch(model,seed,case,pos,vel,'normal','original',capture,observation_s=2.3)
                if policy.startswith('geometry_'):
                    with patch.object(matched_proximal,'ProximalCushionClosure',factory):row,digits,motion,joints=simulate()
                    if len(hand)!=1:raise AssertionError('Expected one geometry hand controller')
                    stats=hand[0].diagnostics()
                    if args.audit_gate:
                        for reason in ('outside_window','no_loaded_contact','ambiguous_normal','opposing_normals','no_digit_selected','selected'):
                            stats['gate_'+reason+'_steps']=hand[0].gate_counts[reason]
                    if policy=='geometry_shadow' and stats['geometry_delivered_steps']!=0:raise AssertionError('Shadow issued extra command')
                    if stats['geometry_max_torque_delta_Nm']>.200001:raise AssertionError('Geometry bias exceeded limit')
                else:
                    row,digits,motion,joints=simulate()
                    stats={key:0 for key in ('geometry_active_steps','geometry_selection_steps','geometry_selected_mask','geometry_delivered_steps','geometry_max_torque_delta_Nm')}
                if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or row['first_contact_s']!=base['first_contact_s'] or not row['accepted']:
                    raise AssertionError(f'First-contact mismatch: {seed}/{case}/{policy}')
                row.update(capture=f'{seed}_{case}',policy=policy,**stats);trials.append(row)
                save(folder/f'{policy}_digits.csv',digits);save(folder/f'{policy}_tangential.csv',motion);save(folder/f'{policy}_joints.csv',joints)
                save(args.output_dir/'trials.csv',trials)
                print(f'{seed}/{case} {policy}: held={row["held"]} q={row["qualified"]} drift={row["drift_mm"]:.2f} mm delivered={stats["geometry_delivered_steps"]} diff={row["first_state_max_abs_diff"]}',flush=True)
    print(f'captures={len(captures)} eligible={sum(x["eligible"] for x in captures)} branches={len(trials)}',flush=True)


if __name__=='__main__':main()
