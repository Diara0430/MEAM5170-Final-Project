"""Confirm a fixed hold-compliance candidate against the realizable ball policy."""
import argparse
import csv
from functools import partial
from pathlib import Path

from controllers import timing
from controllers.blind_hand import blind
from controllers.hold_compliance import HoldComplianceClosure
from controllers.sphere_cage import SphereCageClosure
from experiments.hold_compliance_study import CANDIDATES, CONFIRMATION
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.scanned_study import Diagnostics
from experiments.wind_rolling import run as ball_run
from scene_setup.scene import build_scene


def study(seed,candidate,output):
    if seed not in CONFIRMATION or candidate not in CANDIDATES:
        raise ValueError('Require a frozen confirmation seed and candidate')
    scale=int(candidate.split('_')[1][1:])/100.
    delay=int(candidate.split('_')[2][1:])/1000.
    timing.set_mode('fixed');model=build_scene('ball');center=capture_center(initial(model))
    output.parent.mkdir(parents=True,exist_ok=True);seen=set();header=None
    if output.exists():
        with output.open(newline='',encoding='utf-8') as f:
            reader=csv.DictReader(f);header=reader.fieldnames
            for row in reader:
                key=(int(row['seed']),int(row['case']),row['wind'],row['config'])
                if key in seen or key[0]!=seed or key[2] not in ('calm','steady','gust') or key[3] not in ('realizable',candidate):
                    raise ValueError('Incompatible ball checkpoint')
                seen.add(key)
    with output.open('a',newline='',encoding='utf-8') as f:
        writer=None if header is None else csv.DictWriter(f,fieldnames=header)
        for case,p,v,duration,*_ in throws(center,model.opt.gravity,seed):
            for wind in ('calm','steady','gust'):
                order=('realizable',candidate) if (seed+case)%2 else (candidate,'realizable')
                for config in order:
                    key=(seed,case,wind,config)
                    if key in seen:continue
                    diag=Diagnostics(model,per_group=True);floor=[None]
                    def record(m,d,info,*rest):
                        diag(m,d,info,*rest)
                        if info['floor'] and floor[0] is None and info['first_contact_s'] is not None:
                            floor[0]=1000*(float(d.time)-info['first_contact_s'])
                    factory=(blind(SphereCageClosure) if config=='realizable' else
                             partial(blind(HoldComplianceClosure),lead=0.,hold_delay=delay,gain_scale=scale))
                    row=ball_run(model,seed,case,p,v,duration,wind,'original','normal','wind',.08,
                                 hand_factory=factory,contact_detection_delay=.020,
                                 post_contact_object='predictive',record_frame=record)
                    item=dict(seed=seed,case=case,wind=wind,config=config,accepted=row['accepted'],
                              contacted=row['contacted'],held=row['held'],qualified=row['qualified'],
                              first_contact_s=row['first_contact_s'],drift_mm=row['drift_mm'],
                              peak_speed=row['peak_speed'],peak_accel=row['peak_accel'],floor_ms=floor[0],**diag.summary())
                    if writer is None:
                        header=list(item);writer=csv.DictWriter(f,fieldnames=header);writer.writeheader()
                    if set(item)!=set(header):raise ValueError('Incompatible ball output schema')
                    writer.writerow(item);f.flush();seen.add(key)
                    print('ball',seed,case,wind,config,'held',item['held'],'qualified',item['qualified'],flush=True)
    print('completed',len(seen),'expected',8*3*2,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--candidate',choices=CANDIDATES,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();study(a.seed,a.candidate,a.output)
