"""Matched comparison of original, all-short and index-only proximal closure."""
import argparse
from pathlib import Path
from unittest.mock import patch

from controllers.selective_proximal import SelectiveIndexClosure
from experiments import matched_proximal, matched_contact_audit
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,default=list(range(8)))
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if any(c not in range(8) for c in a.cases) or any(len(set(x))!=len(x) for x in (a.seeds,a.cases,a.profiles)):
        p.error('Unique seeds, cases 0-7 and profiles required')
    m=build_scene('box');center=capture_center(initial(m));trials=[];frames=[]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,m.opt.gravity,seed):
            if case not in a.cases:continue
            for profile in a.profiles:
                baseline,capture,_=matched_contact_audit.run_one(m,seed,case,pos,vel,profile,1.)
                baseline['policy']='captured';trials.append(baseline)
                print(seed,case,profile,'capture',baseline['accepted'],flush=True)
                if not baseline['accepted'] or capture['first_contact'] is None:
                    save(a.output_dir/'trials.csv',trials);continue
                for policy,scale in (('original',1.),('all_short',.75),('index_short',.75)):
                    # 后两者的接触前执行器指令严格相同；接触后参考分别调整。
                    if policy=='index_short':
                        with patch.object(matched_proximal,'ProximalCushionClosure',SelectiveIndexClosure):
                            row,_,trace=matched_contact_audit.run_one(m,seed,case,pos,vel,profile,scale,capture)
                    else:
                        row,_,trace=matched_contact_audit.run_one(m,seed,case,pos,vel,profile,scale,capture)
                    if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9:
                        raise AssertionError('First-contact mismatch')
                    if row['first_contact_s']!=baseline['first_contact_s'] or not row['accepted']:
                        raise AssertionError('Acceptance or contact changed during replay')
                    row['policy']=policy;trials.append(row)
                    previous=None
                    for f in trace:
                        state=tuple(f[k] for k in ('loaded_mask','stable_opposed','raw_finger_contact','floor'))
                        step=round(f['ms']/(1000*m.opt.timestep))
                        if step%5==0 or state!=previous:
                            frames.append(dict(seed=seed,case=case,profile=profile,policy=policy,**f))
                        previous=state
                    print(seed,case,profile,policy,'held',row['held'],'gap',row['first_gap_300_800_ms'],flush=True)
                save(a.output_dir/'trials.csv',trials);save(a.output_dir/'frames.csv',frames)


if __name__=='__main__':main()
