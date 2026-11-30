"""Matched original/shadow/active comparison for bounded contact-phase feedback."""
import argparse
from pathlib import Path
from unittest.mock import patch
from controllers.contact_phase_closure import ContactPhaseClosure
from experiments import matched_contact_audit,matched_proximal
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


POLICIES=('original','shadow','active','original_repeat')
EMPTY=dict(phase_shadow=0,phase_gated_steps=0,phase_modified_steps=0,middle_max_delay_ms=0.,
           ring_max_delay_ms=0.,middle_delay_exhausted=0,ring_delay_exhausted=0)


def run_policy(m,seed,case,pos,vel,profile,policy,capture):
    hands=[]
    def factory(model,hand,*,scale):
        controller=ContactPhaseClosure(model,hand,scale=scale,shadow=policy=='shadow')
        hands.append(controller);return controller
    if policy in ('shadow','active'):
        with patch.object(matched_proximal,'ProximalCushionClosure',factory):
            row,_,frames=matched_contact_audit.run_one(m,seed,case,pos,vel,profile,1.,capture)
    else:row,_,frames=matched_contact_audit.run_one(m,seed,case,pos,vel,profile,1.,capture)
    stats=hands[0].diagnostics() if hands else EMPTY.copy()
    row.update(policy=policy,**stats)
    if policy=='shadow' and stats['phase_modified_steps']!=0:raise AssertionError('Shadow modified reference')
    return row,frames


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if any(c not in range(8) for c in a.cases) or any(len(set(x))!=len(x) for x in (a.seeds,a.cases,a.profiles)):
        p.error('Unique seeds, cases 0-7 and profiles required')
    a.output_dir.mkdir(parents=True,exist_ok=True);m=build_scene('box');center=capture_center(initial(m));rows=[];frames=[]
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,m.opt.gravity,seed):
            if case not in a.cases:continue
            for profile in a.profiles:
                base,capture,_=matched_contact_audit.run_one(m,seed,case,pos,vel,profile,1.)
                base.update(policy='captured',**EMPTY);rows.append(base)
                if not base['accepted'] or capture['first_contact'] is None:
                    print(seed,case,profile,'capture ineligible',base['accepted'],capture['first_contact'],flush=True)
                    save(a.output_dir/'trials.csv',rows);continue
                shift=(seed+case+(profile=='noisy'))%len(POLICIES)
                for policy in POLICIES[shift:]+POLICIES[:shift]:
                    row,trace=run_policy(m,seed,case,pos,vel,profile,policy,capture)
                    diff=row['first_state_max_abs_diff']
                    if diff is None or diff>1e-9 or row['first_contact_s']!=base['first_contact_s'] or not row['accepted']:
                        raise AssertionError(f'First-contact mismatch: {seed}/{case}/{profile}/{policy} {diff}')
                    rows.append(row);previous=None
                    for f in trace:
                        state=tuple(f[k] for k in ('loaded_mask','stable_opposed','raw_finger_contact','floor'))
                        step=round(f['ms']/(1000*m.opt.timestep))
                        if step%5==0 or state!=previous:
                            frames.append(dict(seed=seed,case=case,profile=profile,policy=policy,**f))
                        previous=state
                    print(seed,case,profile,policy,'held',row['held'],'floor',row['floor_s'],
                          'gate',row['phase_gated_steps'],'changed',row['phase_modified_steps'],flush=True)
                save(a.output_dir/'trials.csv',rows)
                if frames:save(a.output_dir/'contacts.csv',frames)
    print('captures',sum(r['policy']=='captured' for r in rows),'replays',sum(r['policy']!='captured' for r in rows),flush=True)


if __name__=='__main__':main()
