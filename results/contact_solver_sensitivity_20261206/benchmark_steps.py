"""Benchmark one MuJoCo step from copied recorded snapshots; not a real-time test."""
from pathlib import Path
import csv,random,time
import numpy as np
import mujoco
from scene_setup.scene import build_scene

p=Path(__file__).resolve().parent
variants=(0,1,3,5,20);n=200;warm=20
records=[];rng=random.Random(5170)
for seed,case in ((21042,1),(21045,1)):
 model=build_scene('box');base=mujoco.MjData(model);work=mujoco.MjData(model)
 with np.load(p/f'seed{seed}_case{case}'/'baseline_state.npz',allow_pickle=False) as state:
  for key in ('qpos','qvel','act','ctrl','qfrc_applied','xfrc_applied'):getattr(base,key)[:]=state[key]
  base.time=float(state['time']);warmstart=state['qacc_warmstart'].copy()
 model.opt.noslip_iterations=0;mujoco.mj_forward(model,base);base.qacc_warmstart[:]=warmstart
 contacts=base.ncon
 for index in range(n+warm):
  order=list(variants);rng.shuffle(order)
  for iterations in order:
   model.opt.noslip_iterations=iterations
   mujoco.mj_copyData(work,model,base)
   start=time.perf_counter_ns();mujoco.mj_step(model,work);elapsed=time.perf_counter_ns()-start
   if index>=warm:records.append(dict(seed=seed,case=case,noslip_iterations=iterations,sample=index-warm,elapsed_us=elapsed/1000,initial_contacts=contacts))
model.opt.noslip_iterations=0
with (p/'analysis'/'step_timing_samples.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
summary=[]
for seed,case in ((21042,1),(21045,1)):
 for iterations in variants:
  group=[x['elapsed_us'] for x in records if x['seed']==seed and x['case']==case and x['noslip_iterations']==iterations]
  summary.append(dict(seed=seed,case=case,noslip_iterations=iterations,n=len(group),median_us=float(np.median(group)),p95_us=float(np.percentile(group,95))))
with (p/'analysis'/'step_timing_summary.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
for r in summary:print(r)
