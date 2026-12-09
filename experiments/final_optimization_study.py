"""Run the fixed, registered final evaluation with restartable per-seed checkpoints."""
import argparse,csv,time
from pathlib import Path
from unittest.mock import patch
from controllers import timing
from controllers.catching_mpc import CatchingMPC
from experiments.final_catch import catch_ball,catch_object
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from experiments.scanned_study import TEST,ORIGINAL
from scene_setup.scene import build_scene
SEEDS=tuple(range(960201,960207)); SETTINGS=('realizable','upper_bound')
TASKS=[(s,'none') for s in ORIGINAL+TEST]+[('ball',w) for w in ('calm','steady','gust','strong')]

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.seed not in SEEDS:raise ValueError('Unregistered seed')
 timing.set_mode('fixed');a.output.parent.mkdir(parents=True,exist_ok=True);seen=set();fields=None
 if a.output.exists():
  with a.output.open(newline='',encoding='utf-8') as f:
   reader=csv.DictReader(f);fields=reader.fieldnames
   for row in reader:
    key=(row['task'],row['wind'],int(row['case']),row['setting'])
    if key in seen or int(row['seed'])!=a.seed:raise ValueError('Invalid checkpoint')
    seen.add(key)
 with a.output.open('a',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=fields) if fields else None
  for task,wind in TASKS:
   model=build_scene(task);center=capture_center(initial(model))
   for case,start,velocity,duration,*_ in throws(center,model.opt.gravity,a.seed):
    for setting in (SETTINGS if (a.seed+case)%2 else SETTINGS[::-1]):
     key=(task,wind,case,setting)
     if key in seen:continue
     cpu=[];wall=[];depth=[0];solve=CatchingMPC.solve
     def timed(*args,**kwargs):
      outer=depth[0]==0;depth[0]+=1;c=time.process_time();w=time.perf_counter()
      try:return solve(*args,**kwargs)
      finally:
       depth[0]-=1
       if outer:cpu.append(time.process_time()-c);wall.append(time.perf_counter()-w)
     with patch.object(CatchingMPC,'solve',timed):
      if task=='ball':r=catch_ball(model,a.seed,case,start,velocity,duration,wind,setting)
      else:r=catch_object(model,a.seed,case,start,velocity,task,setting,object_policy='predictive_tight25')
     out=dict(seed=a.seed,task=task,wind=wind,case=case,setting=setting,policy='ball_final' if task=='ball' else 'predictive_tight25',
      contacted=r['contacted'],held=r['held'],qualified=r['qualified'],first_contact_s=r['first_contact_s'],
      peak_accel=r['peak_accel'],drift_mm=r['drift_mm'],mpc_solves=len(cpu),mpc_process_cpu_s=sum(cpu),mpc_wall_s=sum(wall))
     if writer is None:fields=list(out);writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
     writer.writerow(out);f.flush();seen.add(key);print(a.seed,*key,'held',out['held'],'qualified',out['qualified'],flush=True)
 print('completed',len(seen),'expected',len(TASKS)*8*len(SETTINGS),flush=True)
if __name__=='__main__':main()
