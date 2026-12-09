"""Separately sample true process CPU and elapsed MPC time in fixed decision mode."""
import argparse,csv,time
from pathlib import Path
from unittest.mock import patch
from controllers import timing
from controllers.blind_hand import blind
from controllers.catching_mpc import CatchingMPC
from controllers.lead_closure import LeadClosure
from experiments import shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from scene_setup.scene import build_scene

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();timing.set_mode('fixed');samples=[]
 for method in ('support','predictive_tight25'):
  model=build_scene('scan_dog');center=capture_center(initial(model));case,start,vel,*_=next(iter(throws(center,model.opt.gravity,1301)))
  solve=CatchingMPC.solve;depth=[0]
  def timed(*args,**kwargs):
   outer=depth[0]==0;depth[0]+=1;c=time.process_time();w=time.perf_counter()
   try:return solve(*args,**kwargs)
   finally:
    depth[0]-=1
    if outer:samples.append(dict(method=method,solve=len([r for r in samples if r['method']==method]),process_cpu_ms=1000*(time.process_time()-c),wall_ms=1000*(time.perf_counter()-w)))
  with patch.object(CatchingMPC,'solve',timed):
   row=shape_catch.simulate(model,1301,case,start,vel,'normal',method,shape='scan_dog',spins=(2.,5.,10.),hand_factory=blind(LeadClosure),grasp='early_close',contact_detection_delay=.020,post_contact_object='predictive')
  print(method,'held',row['held'],'qualified',row['qualified'],'samples',sum(r['method']==method for r in samples))
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('x',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)
if __name__=='__main__':main()
