"""Evaluator-only paired prediction-vs-contact diagnostics in the realizable setting."""
import argparse, csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from controllers import timing
from controllers.blind_hand import blind
from controllers.lead_closure import LeadClosure
from experiments import shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene

SHAPES=('box','cylinder','ellipsoid','rock')

def error(model_pose, actual_pose):
    if model_pose is None: return (None,None)
    position=float(1000*np.linalg.norm(model_pose[:3]-actual_pose[:3]))
    a=Rotation.from_quat(np.roll(model_pose[3:],-1));b=Rotation.from_quat(np.roll(actual_pose[3:],-1))
    return position,float(np.rad2deg((a.inv()*b).magnitude()))

class Audit:
    def __init__(self): self.predicted=None;self.actual=None
    def __call__(self, **event):
        pos,rot=error(event['model_pose'],event['actual_pose'])
        summary=dict(time_s=event['t'],position_mm=pos,rotation_deg=rot,accel=event['first_step_peak_accel'])
        if event['predicted_onset']: self.predicted=summary
        if event['actual_onset']: self.actual=summary
    def summary(self):
        p,a=self.predicted,self.actual
        return dict(predicted_contact_s=None if p is None else p['time_s'],
            actual_contact_s=None if a is None else a['time_s'],
            prediction_minus_actual_ms=None if p is None or a is None else 1000*(p['time_s']-a['time_s']),
            position_error_at_prediction_mm=None if p is None else p['position_mm'],
            rotation_error_at_prediction_deg=None if p is None else p['rotation_deg'],
            position_error_at_actual_mm=None if a is None else a['position_mm'],
            rotation_error_at_actual_deg=None if a is None else a['rotation_deg'],
            first_contact_accel=None if a is None else a['accel'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args()
    timing.set_mode('fixed'); ref={}
    with a.reference.open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['config']=='realizable' and r['shape'] in SHAPES: ref[(r['shape'],int(r['scenario']))]=r
    if len(ref)!=len(SHAPES)*8:raise ValueError('Incomplete archived baseline')
    a.output.parent.mkdir(parents=True,exist_ok=True);seen=set();fields=None
    if a.output.exists():
        with a.output.open(newline='',encoding='utf-8') as f:
            reader=csv.DictReader(f);fields=reader.fieldnames
            for r in reader:
                key=(r['shape'],int(r['case']))
                if key in seen or int(r['seed'])!=a.seed:raise ValueError('Bad checkpoint')
                seen.add(key)
    with a.output.open('a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields) if fields else None
        for shape in SHAPES:
            model=build_scene(shape);center=capture_center(initial(model))
            for case,start,vel,*_ in throws(center,model.opt.gravity,a.seed):
                if (shape,case) in seen:continue
                audit=Audit();row=shape_catch.simulate(model,a.seed,case,start,vel,'normal','support',shape=shape,
                    spins=(2.,5.,10.),hand_factory=blind(LeadClosure),grasp='early_close',
                    contact_detection_delay=.020,post_contact_object='predictive',contact_prediction_observer=audit)
                prior=ref[(shape,case)]
                for key in ('accepted','contacted','held','qualified','first_contact_s','peak_accel'):
                    if str(row.get(key))!=prior[key]:raise AssertionError(f'Instrumentation changed {shape}/{case}/{key}: {row.get(key)} vs {prior[key]}')
                out=dict(seed=a.seed,shape=shape,case=case,held=row['held'],qualified=row['qualified'],
                         peak_accel=row['peak_accel'],**audit.summary())
                if writer is None:fields=list(out);writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
                writer.writerow(out);f.flush();seen.add((shape,case));print(shape,a.seed,case,out,flush=True)
    print('completed',len(seen))
if __name__=='__main__':main()
