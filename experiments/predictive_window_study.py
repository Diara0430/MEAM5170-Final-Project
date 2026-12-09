"""Paired development and preregistered confirmation for predictive-window margin."""
import argparse,csv
from pathlib import Path
from controllers import timing
from controllers.blind_hand import blind
from controllers.lead_closure import LeadClosure
from experiments import shape_catch
from experiments.hold_compliance_study import DEVELOPMENT
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from experiments.scanned_study import DEV,TEST,ORIGINAL
from scene_setup.scene import build_scene

CONFIRM=tuple(range(844101,844107))
METHODS={'baseline':'support','window':'predictive_tight25'}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True)
 p.add_argument('--phase',choices=('development','confirmation'),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.seed not in (DEVELOPMENT if a.phase=='development' else CONFIRM):raise ValueError('Seed not registered')
 shapes=(DEV if a.phase=='development' else TEST)+ORIGINAL
 configs=('window',) if a.phase=='development' else ('baseline','window')
 timing.set_mode('fixed');a.output.parent.mkdir(parents=True,exist_ok=True);seen=set();fields=None
 if a.output.exists():
  with a.output.open(newline='',encoding='utf-8') as f:
   reader=csv.DictReader(f);fields=reader.fieldnames
   for r in reader:
    key=(r['shape'],int(r['case']),r['config'])
    if key in seen or int(r['seed'])!=a.seed or key[0] not in shapes or key[2] not in configs:raise ValueError('Invalid checkpoint')
    seen.add(key)
 with a.output.open('a',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=fields) if fields else None
  for shape in shapes:
   model=build_scene(shape);center=capture_center(initial(model))
   for case,start,vel,*_ in throws(center,model.opt.gravity,a.seed):
    order=configs if (a.seed+case)%2 else configs[::-1]
    for config in order:
     key=(shape,case,config)
     if key in seen:continue
     row=shape_catch.simulate(model,a.seed,case,start,vel,'normal',METHODS[config],shape=shape,
      spins=(2.,5.,10.),hand_factory=blind(LeadClosure),grasp='early_close',contact_detection_delay=.020,post_contact_object='predictive')
     out=dict(seed=a.seed,shape=shape,case=case,config=config,accepted=row['accepted'],contacted=row['contacted'],
      first_contact_s=row['first_contact_s'],held=row['held'],qualified=row['qualified'],peak_accel=row['peak_accel'],
      drift_mm=row['drift_mm'],window_steps=row.get('predictive_window_steps',0),median_qp_cpu_ms=row['median_qp_cpu_ms'],p95_qp_cpu_ms=row['p95_qp_cpu_ms'])
     if writer is None:fields=list(out);writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
     writer.writerow(out);f.flush();seen.add(key);print(a.phase,a.seed,*key,'held',out['held'],'qualified',out['qualified'],'window',out['window_steps'],flush=True)
 print('completed',len(seen),'expected',len(shapes)*8*len(configs),flush=True)
if __name__=='__main__':main()
