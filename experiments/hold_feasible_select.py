"""Select a gravity-score palm tilt only after kinematic feasibility checks."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from controllers import timing
from experiments import contact_preview, shape_catch
from experiments.hold_ik_pilot import prepare, run
from experiments.hold_tilt_shadow import SnapshotRecorder, candidate_scores, MIN_GAIN
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene


DURATIONS = (.8, 1.2, 1.6)


def choose(model, snapshot, contacts, palm):
    candidates=list(candidate_scores(contacts,palm,model.opt.gravity,
        model.body_mass[model.body('projectile').id],model.geom_rbound[model.geom('projectile').id]))
    level=candidates[0]['load_factor_half_mu']
    ranked=sorted(candidates[1:],key=lambda c:c['load_factor_half_mu'],reverse=True)
    attempts=[]
    for candidate in ranked:
        gain=candidate['load_factor_half_mu']-level
        if gain < MIN_GAIN or candidate['load_factor_half_mu'] < 1.:
            continue
        for duration in DURATIONS:
            _,_,checks=prepare(model,snapshot,candidate['palm_x_deg'],candidate['palm_y_deg'],duration)
            attempts.append(dict(x_deg=candidate['palm_x_deg'],y_deg=candidate['palm_y_deg'],
                score=candidate['load_factor_half_mu'],gain=gain,duration_s=duration,**checks))
            if checks['reason']=='ok':
                return candidate,duration,attempts
    return None,None,attempts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=2311)
    p.add_argument('--shapes',nargs='+',choices=['box','cylinder','ellipsoid','rock'],default=['box','rock'])
    p.add_argument('--cases',nargs='+',type=int,default=[0,1,4,7])
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();timing.set_mode('fixed');a.output_dir.mkdir(parents=True,exist_ok=True)
    all_attempts=[];branches=[];samples=[]
    for shape in a.shapes:
        model=build_scene(shape);center=capture_center(initial(model))
        for case,pos,vel,*_ in throws(center,model.opt.gravity,a.seed):
            if case not in a.cases:continue
            observer=SnapshotRecorder(model);holder={};original=contact_preview.run_case
            def wrap(*args,**kwargs):
                previous=kwargs['step_observer']
                def both(m,d,t,onset,close,velocity,reference):
                    previous(m,d,t,onset,close,velocity,reference)
                    step=round((t-onset)/m.opt.timestep)
                    if step in observer.steps:
                        observer.observe(m,d,t,onset,close,velocity,reference)
                        copied=mujoco.MjData(m);mujoco.mj_copyData(copied,m,d)
                        holder[observer.steps[step]]=copied
                kwargs['step_observer']=both
                return original(*args,**kwargs)
            with patch.object(contact_preview,'run_case',wrap):
                outcome=shape_catch.simulate(model,a.seed,case,pos,vel,'normal','support',shape=shape)
            chosen=None
            for ms,contacts,palm,speed,omega in observer.snapshots:
                ready=bool(outcome['accepted'] and len({c[0] for c in contacts})>=2 and speed<=.05 and omega<=1.)
                item=dict(shape=shape,case=case,ms=ms,ready=int(ready),relative_speed=speed,
                          relative_angular_speed=omega,original_held=outcome['held'])
                if ready and chosen is None:
                    candidate,duration,attempts=choose(model,holder[ms],contacts,palm)
                    all_attempts.extend(dict(**item,**v) for v in attempts)
                    if candidate is not None:
                        chosen=(ms,candidate,duration)
                        item.update(selected=1,x_deg=candidate['palm_x_deg'],y_deg=candidate['palm_y_deg'],duration_s=duration)
                samples.append(item)
            if chosen is None:
                branches.append(dict(shape=shape,case=case,policy='selected',reason='no_feasible_selection',
                                     original_held=outcome['held']))
                print(shape,case,'no feasible selection',flush=True)
                continue
            ms,candidate,duration=chosen
            options=(('hold',0.,0.),('fixed',0.,10.),
                     ('selected',candidate['palm_x_deg'],candidate['palm_y_deg']))
            for policy,x,y in options:
                result=run(model,holder[ms],x,y,duration=duration)
                row=dict(shape=shape,case=case,ms=ms,policy=policy,x_deg=x,y_deg=y,
                         duration_s=duration,original_held=outcome['held'],**result)
                branches.append(row);print(row,flush=True)
    for name,rows in (('samples',samples),('candidates',all_attempts),('branches',branches)):
        if not rows:continue
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (a.output_dir/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


if __name__=='__main__':main()
