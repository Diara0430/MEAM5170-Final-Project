"""Compare independent proximal angle and timing changes on matched first-contact states."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
from controllers.proximal_speed import ProximalSpeedClosure
from experiments import matched_contact_audit, matched_proximal
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


VARIANTS=(('control',1.,1.),('angle_85',.85,1.),('duration_150',1.,1.5),
          ('duration_200',1.,2.),('control_repeat',1.,1.))


def run_variant(model,seed,case,pos,vel,profile,scale,multiplier,capture=None):
    def factory(m,hand,scale):
        return ProximalSpeedClosure(m,hand,scale=scale,duration_multiplier=multiplier)
    with patch.object(matched_proximal,'ProximalCushionClosure',factory):
        return matched_contact_audit.run_one(model,seed,case,pos,vel,profile,scale,capture)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if any(c not in range(8) for c in a.cases) or any(len(set(x))!=len(x) for x in (a.seeds,a.cases,a.profiles)):
        p.error('Unique seeds, cases 0-7 and profiles required')
    a.output_dir.mkdir(parents=True,exist_ok=True);m=build_scene('box');center=capture_center(initial(m));rows=[];frames=[]
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,m.opt.gravity,seed):
            if case not in a.cases:continue
            for profile in a.profiles:
                base,capture,_=run_variant(m,seed,case,pos,vel,profile,1.,1.)
                rows.append(dict(variant='captured',duration_multiplier=1.,**base))
                if not base['accepted'] or capture['first_contact'] is None:
                    print(seed,case,profile,'capture ineligible: accepted',base['accepted'],
                          'contact',capture['first_contact'],flush=True)
                    save(a.output_dir/'trials.csv',rows);continue
                # 轮换变体顺序，减少固定运行顺序对计算时序的影响。
                shift=(seed+case+(profile=='noisy'))%len(VARIANTS)
                order=VARIANTS[shift:]+VARIANTS[:shift]
                for name,scale,multiplier in order:
                    row,_,trace=run_variant(m,seed,case,pos,vel,profile,scale,multiplier,capture)
                    difference=row['first_state_max_abs_diff']
                    if difference is None or difference>1e-9 or row['first_contact_s']!=base['first_contact_s'] or not row['accepted']:
                        raise AssertionError(f'First-contact mismatch for {seed}/{case}/{profile}/{name}: {difference}')
                    rows.append(dict(variant=name,duration_multiplier=multiplier,**row))
                    previous=None
                    for f in trace:
                        state=tuple(f[k] for k in ('loaded_mask','stable_opposed','raw_finger_contact','floor'))
                        step=round(f['ms']/(1000*m.opt.timestep))
                        if step%5==0 or state!=previous:
                            frames.append(dict(seed=seed,case=case,profile=profile,variant=name,**f))
                        previous=state
                    print(seed,case,profile,name,'held',row['held'],'floor',row['floor_s'],
                          'gap',row['first_gap_300_800_ms'],'first-state-diff',difference,flush=True)
                save(a.output_dir/'trials.csv',rows)
                if frames:save(a.output_dir/'contacts.csv',frames)
    print('captured',sum(r['variant']=='captured' for r in rows),'replays',sum(r['variant']!='captured' for r in rows),flush=True)


if __name__=='__main__':main()
