"""Record matched object impulse balances for cuboid catch replays."""
import argparse
from pathlib import Path
from unittest.mock import patch
from experiments import matched_contact_audit,phase_loss_audit
from experiments.contact_tangential_audit import ContactMotionAudit
from experiments.intercept_tracking import initial
from experiments.object_impulse_audit import ObjectImpulseAudit
from experiments.observed_long_arc import capture_center,throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


POLICIES=('original','shadow','active','original_repeat')


class ImpulseProbe(ContactMotionAudit):
    def __init__(self,model):
        super().__init__(model);self.impulse=ObjectImpulseAudit(model)
    def observe(self,model,data,t,onset,close,previous_velocity,reference):
        super().observe(model,data,t,onset,close,previous_velocity,reference)
        self.impulse.record(model,data,t,onset,previous_velocity)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--case',type=int,choices=range(8),required=True);p.add_argument('--profile',choices=('normal','noisy'),required=True)
    p.add_argument('--captures',type=int,default=2);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if not 1<=a.captures<=10:p.error('captures must be 1-10')
    a.output_dir.mkdir(parents=True,exist_ok=True);m=build_scene('box');center=capture_center(initial(m))
    case,pos,vel,*_=next(x for x in throws(center,m.opt.gravity,a.seed) if x[0]==a.case);captures=[];trials=[];series=[]
    for attempt in range(a.captures):
        base,capture,_=matched_contact_audit.run_one(m,a.seed,case,pos,vel,a.profile,1.)
        eligible=bool(base['accepted'] and capture['first_contact'] is not None)
        captures.append(dict(seed=a.seed,case=a.case,profile=a.profile,capture=attempt+1,
            eligible=int(eligible),accepted=base['accepted'],first_contact_s=base['first_contact_s'],held=base['held']))
        save(a.output_dir/'captures.csv',captures)
        if not eligible:print('capture',attempt+1,'ineligible',flush=True);continue
        shift=(a.seed+a.case+attempt)%len(POLICIES)
        for policy in POLICIES[shift:]+POLICIES[:shift]:
            holders=[]
            def factory(model):
                probe=ImpulseProbe(model);holders.append(probe);return probe
            with patch.object(phase_loss_audit,'ContactMotionAudit',factory):
                row,_,_,_=phase_loss_audit.run_branch(m,a.seed,case,pos,vel,a.profile,policy,capture)
            if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or row['first_contact_s']!=base['first_contact_s'] or not row['accepted']:
                raise AssertionError('First-contact mismatch')
            if len(holders)!=1:raise AssertionError('Unexpected probe count')
            impulse=holders[0].impulse.rows
            trials.append(dict(seed=a.seed,case=a.case,profile=a.profile,capture=attempt+1,policy=policy,
                held=row['held'],qualified=row['qualified'],floor_s=row['floor_s'],first_contact_s=row['first_contact_s'],
                first_state_max_abs_diff=row['first_state_max_abs_diff'],deadline_misses=row['deadline_misses'],frames=len(impulse)))
            series.extend(dict(seed=a.seed,case=a.case,profile=a.profile,capture=attempt+1,policy=policy,**r) for r in impulse)
            print('capture',attempt+1,policy,'held',row['held'],'floor',row['floor_s'],'samples',len(impulse),flush=True)
        save(a.output_dir/'trials.csv',trials)
        if series:save(a.output_dir/'impulses.csv',series)
    print('captures',len(captures),'eligible',sum(r['eligible'] for r in captures),'trials',len(trials),flush=True)


if __name__=='__main__':main()
