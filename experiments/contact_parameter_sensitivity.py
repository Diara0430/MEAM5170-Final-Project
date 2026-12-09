"""Controlled post-contact material sensitivity; no default model changes."""
import argparse,csv,json,platform,sys
from importlib import metadata
from pathlib import Path
from unittest.mock import patch
import numpy as np

VARIANTS=(('baseline',1.,None),('baseline_repeat',1.,None),('friction_075',.75,None),
          ('friction_125',1.25,None),('timeconst_012',1.,.012),('timeconst_030',1.,.030))
STATE=('qpos','qvel','act','ctrl','qacc_warmstart','qfrc_applied','xfrc_applied')


def save(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[21041,21042,21044,21045]);p.add_argument('--cases',nargs='+',type=int,default=[0,1]);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if any(x<0 for x in a.seeds) or any(x not in range(8) for x in a.cases) or len(set(a.seeds))!=len(a.seeds) or len(set(a.cases))!=len(a.cases):p.error('Use unique nonnegative seeds and cases 0–7')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    from controllers import timing
    from controllers.contact_closure import ContactClosure
    from controllers.hand import LeapHand
    from experiments import matched_contact_audit,phase_loss_audit
    from experiments.intercept_tracking import initial
    from experiments.observed_long_arc import capture_center,throws
    from scene_setup.scene import build_scene
    timing.set_mode('fixed');model=build_scene('box');center=capture_center(initial(model))
    mapping=ContactClosure(model,LeapHand(model));hand=set(mapping.group);projectile=mapping.projectile
    geom_ids=sorted(hand|{projectile})
    for j in range(model.npair):
        if (model.pair_geom1[j]==projectile and model.pair_geom2[j] in hand) or (model.pair_geom2[j]==projectile and model.pair_geom1[j] in hand):
            raise ValueError('Explicit hand-object pairs require separate material modification')
    original_friction=model.geom_friction.copy();original_solref=model.geom_solref.copy()
    if model.opt.noslip_iterations!=0 or any(model.geom_solref[g,0]<=0 or model.geom_solref[g,1]<=0 for g in geom_ids):
        raise ValueError('Requires standard positive solref and no-slip disabled')
    info=dict(seeds=a.seeds,cases=a.cases,timing='fixed',timestep_s=float(model.opt.timestep),
              intervention_s_after_contact=.3,noslip_iterations=int(model.opt.noslip_iterations),
              variants=VARIANTS,geom_ids=geom_ids,explicit_hand_object_pairs=0,python=sys.version,platform=platform.platform(),
              packages={x:metadata.version(x) for x in ('numpy','scipy','mujoco','osqp')},
              note='At matched 300-ms snapshot, scale tangential friction of both object and hand or set positive solref time constant of both. Object-floor contact may also change. Numerical model changes, not controller improvement.')
    (a.output_dir/'metadata.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    captures=[];trials=[]
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
            if case not in a.cases:continue
            base,capture,_=matched_contact_audit.run_one(model,seed,case,pos,vel,'normal',1.)
            eligible=bool(base['accepted'] and capture['first_contact'] is not None)
            captures.append(dict(seed=seed,case=case,accepted=base['accepted'],contact_s=base['first_contact_s'],held=base['held'],eligible=int(eligible)))
            save(a.output_dir/'captures.csv',captures)
            if not eligible:print(f'{seed}/{case} capture ineligible',flush=True);continue
            folder=a.output_dir/f'seed{seed}_case{case}';folder.mkdir();reference=None
            for name,friction_scale,timeconst in VARIANTS:
                model.geom_friction[:]=original_friction;model.geom_solref[:]=original_solref
                record=matched_contact_audit.DigitAudit.record;snapshot={};effective=[]
                def switch_and_audit(self,m,d,info,observer,tracker):
                    record(self,m,d,info,observer,tracker)
                    onset=info['first_contact_s']
                    if onset is None:return
                    if snapshot and not effective and float(d.time)>float(snapshot['time'])+.5*m.opt.timestep:
                        for c in d.contact:
                            if (c.geom1==projectile and c.geom2 in hand) or (c.geom2==projectile and c.geom1 in hand):
                                if c.efc_address>=0:effective.append((float(c.friction[0]),float(c.solref[0])))
                    if snapshot or float(d.time)-onset<.3-1e-9:return
                    snapshot.update({key:np.asarray(getattr(d,key)).copy() for key in STATE});snapshot['time']=np.asarray(float(d.time))
                    m.geom_friction[geom_ids,0]=original_friction[geom_ids,0]*friction_scale
                    if timeconst is not None:m.geom_solref[geom_ids,0]=timeconst
                try:
                    with patch.object(matched_contact_audit.DigitAudit,'record',switch_and_audit):
                        row,digits,motion,joints=phase_loss_audit.run_branch(model,seed,case,pos,vel,'normal','original',capture,observation_s=2.3)
                finally:
                    model.geom_friction[:]=original_friction;model.geom_solref[:]=original_solref
                if not snapshot:raise RuntimeError(f'No matched hold snapshot: {seed}/{case}/{name}')
                if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or row['first_contact_s']!=base['first_contact_s']:
                    raise AssertionError('First-contact mismatch')
                if reference is None:reference={k:v.copy() for k,v in snapshot.items()}
                diffs=[]
                for k,v in snapshot.items():
                    if v.shape!=reference[k].shape or not np.all(np.isfinite(v)) or not np.all(np.isfinite(reference[k])):raise AssertionError(f'Invalid snapshot {k}')
                    if v.size:diffs.append(float(np.max(np.abs(v-reference[k]))))
                difference=max(diffs,default=0.)
                if difference>1e-9:raise AssertionError(f'Hold snapshot mismatch: {seed}/{case}/{name}: {difference}')
                np.savez_compressed(folder/f'{name}_state.npz',**snapshot)
                row.update(capture=f'{seed}_{case}',policy=name,friction_scale=friction_scale,timeconst_s=timeconst,
                           intervention_time_s=float(snapshot['time']),intervention_state_max_abs_diff=difference,
                           effective_first_contact_count=len(effective),
                           effective_mu_min=min((x[0] for x in effective),default=None),effective_mu_max=max((x[0] for x in effective),default=None),
                           effective_solref_min=min((x[1] for x in effective),default=None),effective_solref_max=max((x[1] for x in effective),default=None))
                trials.append(row)
                for suffix,data in (('digits',digits),('tangential',motion),('joints',joints)):save(folder/f'{name}_{suffix}.csv',data)
                save(a.output_dir/'trials.csv',trials)
                print(f'{seed}/{case} {name}: held={row["held"]} q={row["qualified"]} drift={row["drift_mm"]:.2f} mm effective_mu={row["effective_mu_min"]} tc={row["effective_solref_min"]} diff={difference:.1g}',flush=True)
    print(f'captures={len(captures)} eligible={sum(x["eligible"] for x in captures)} branches={len(trials)}',flush=True)

if __name__=='__main__':main()
