"""Paired whole-flight contact-model sensitivity; independent seed checkpoints."""
import argparse
import csv
import time
from unittest.mock import patch
from controllers.catching_mpc import CatchingMPC
from pathlib import Path
import numpy as np
from controllers import timing
from controllers.contact_closure import ContactClosure
from controllers.hand import LeapHand
from experiments.final_catch import catch_ball, catch_object
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene

SHAPES = ('box', 'cylinder', 'ellipsoid', 'rock')
SETTINGS = ('baseline', 'noslip5', 'stiff_dt05', 'friction075', 'friction125')
CASES = (0, 1, 2, 3)

def configure(model, setting):
    if setting not in SETTINGS: raise ValueError(setting)
    mapping = ContactClosure(model, LeapHand(model))
    projectile, hand = mapping.projectile, set(mapping.group)
    ids = sorted(hand | {projectile})
    if any((model.pair_geom1[j] == projectile and model.pair_geom2[j] in hand) or
           (model.pair_geom2[j] == projectile and model.pair_geom1[j] in hand)
           for j in range(model.npair)):
        raise ValueError('Explicit hand-object pair requires separate handling')
    if any(model.geom_solref[g,0] <= 0 or model.geom_solref[g,1] <= 0 for g in ids):
        raise ValueError('Requires positive-format solref')
    if setting == 'noslip5': model.opt.noslip_iterations = 5
    if setting == 'stiff_dt05':
        model.opt.timestep = .0005
        model.geom_solref[ids,0] = .01
    if setting.startswith('friction'):
        model.geom_friction[ids,0] *= .75 if setting == 'friction075' else 1.25
    return ids

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args(); timing.set_mode('fixed')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    seen=set(); fields=None
    if a.output.exists():
        with a.output.open(newline='', encoding='utf-8') as f:
            reader=csv.DictReader(f); fields=reader.fieldnames
            for r in reader:
                key=(r['task'],r['wind'],int(r['seed']),int(r['case']),r['model_setting'])
                if key in seen or key[2]!=a.seed: raise ValueError('Invalid checkpoint')
                seen.add(key)
    tasks=[(shape,'none') for shape in SHAPES]+[('ball','calm'),('ball','steady')]
    with a.output.open('a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields) if fields else None
        for task,wind in tasks:
            baseline=build_scene(task); center=capture_center(initial(baseline))
            generated=[x for x in throws(center,baseline.opt.gravity,a.seed) if x[0] in CASES]
            if len(generated)!=len(CASES): raise ValueError('Throw generation incomplete')
            for case,start,velocity,duration,*_ in generated:
                order=SETTINGS if (a.seed+case)%2 else SETTINGS[::-1]
                for setting in order:
                    key=(task,wind,a.seed,case,setting)
                    if key in seen: continue
                    model=build_scene(task);configure(model,setting)
                    cpu=[]; wall=[]; depth=[0]; solve=CatchingMPC.solve
                    def measured_solve(*args, **kwargs):
                        outer=depth[0]==0; depth[0]+=1
                        c0=time.process_time(); w0=time.perf_counter()
                        try: return solve(*args, **kwargs)
                        finally:
                            depth[0]-=1
                            if outer:
                                cpu.append(time.process_time()-c0); wall.append(time.perf_counter()-w0)
                    with patch.object(CatchingMPC,'solve',measured_solve):
                        if task=='ball':
                            row=catch_ball(model,a.seed,case,start,velocity,duration,wind,'realizable')
                        else:
                            row=catch_object(model,a.seed,case,start,velocity,task,'realizable')
                    out=dict(task=task,wind=wind,seed=a.seed,case=case,model_setting=setting,
                             mpc_solves=len(cpu),mpc_process_cpu_s=sum(cpu),mpc_wall_s=sum(wall),
                             timestep_s=model.opt.timestep,noslip_iterations=model.opt.noslip_iterations,
                             held=row['held'],qualified=row['qualified'],contacted=row['contacted'],
                             first_contact_s=row['first_contact_s'],peak_accel=row['peak_accel'],
                             drift_mm=row['drift_mm'])
                    if writer is None:
                        fields=list(out);writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
                    writer.writerow(out);f.flush();seen.add(key)
                    print(*key, 'held',out['held'],'qualified',out['qualified'],flush=True)
    print('completed',len(seen),'expected',len(tasks)*len(CASES)*len(SETTINGS),flush=True)

if __name__=='__main__': main()
