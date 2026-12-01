"""Offline sensitivity of strict held scoring to short finger-contact gaps."""
import argparse
import csv
from pathlib import Path
import numpy as np

DT_MS=2.
TOLERANCES=(0,2,6,10,20,50)


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def contact_gaps(frames):
    """Find maximal absent-contact runs inside the scoring window."""
    hold=[r for r in frames if 300.-1e-7<=float(r['ms'])<=2300.+1e-7]
    if not hold: return []
    for left,right in zip(hold,hold[1:]):
        if abs(float(right['ms'])-float(left['ms'])-DT_MS)>1e-5:
            raise ValueError('Incomplete or nonuniform digit trace')
    intervals=[];start=None
    for i,row in enumerate(hold):
        absent=int(row['raw_finger_contact'])==0
        if absent and start is None:start=i
        if not absent and start is not None:
            intervals.append((hold[start:i],row));start=None
    if start is not None:intervals.append((hold[start:],None))
    return intervals


def summarize(frames,recorded_held):
    if not frames:raise ValueError('Missing frames')
    gaps=contact_gaps(frames)
    gap_ms=[DT_MS*len(run) for run,_ in gaps]
    complete=float(frames[-1]['ms'])>=2299.9
    floor=any(r['floor']=='1' for r in frames)
    max_drift=max(float(r['drift_mm']) for r in frames)
    # Capture is accepted by the input experiment; floor and displacement stay strict.
    def score(limit):
        if floor or max_drift>25.:return 0
        if not complete:return None
        return int(max(gap_ms,default=0.)<=limit)
    result=dict(complete=int(complete),floor=int(floor),max_drift_mm=max_drift,
                gap_count=len(gaps),total_gap_ms=sum(gap_ms),longest_gap_ms=max(gap_ms,default=0.),
                unrecovered_gap=int(any(recovery is None for _,recovery in gaps)))
    for limit in TOLERANCES:result[f'held_gap_le_{limit}ms']=score(limit)
    strict=result['held_gap_le_0ms']
    if strict is None or strict!=int(recorded_held):
        raise ValueError(f'Strict replay mismatch or incomplete: expected {recorded_held}, got {strict}')
    return result,gaps


def describe_gap(run,recovery,motion,all_frames):
    # The first and last of these are actual post-step object-palm poses.
    first=float(run[0]['ms']);last=float(run[-1]['ms'])
    states={round(float(r['ms']),5):r for r in motion}
    onset=states.get(round(first,5));after=states.get(round(last+20.,5))
    start_idx=next(i for i,r in enumerate(all_frames) if abs(float(r['ms'])-first)<1e-5)
    while start_idx>0 and all_frames[start_idx-1]['raw_finger_contact']=='0':
        if abs(float(all_frames[start_idx]['ms'])-float(all_frames[start_idx-1]['ms'])-DT_MS)>1e-5:
            raise ValueError('Nonuniform pre-window digit trace')
        start_idx-=1
    physical_start=float(all_frames[start_idx]['ms'])
    full_onset=states.get(round(physical_start,5))
    def displacement(origin):
        if origin is None or after is None:return None
        before=np.array([float(origin['obj_palm_'+c+'_mm']) for c in 'xyz'])
        later=np.array([float(after['obj_palm_'+c+'_mm']) for c in 'xyz'])
        return float(np.linalg.norm(later-before))
    angle=None if onset is None or onset['hold_rotation_deg'] in ('','None') else float(onset['hold_rotation_deg'])
    return dict(scoring_start_ms=first,last_absent_ms=last,scoring_duration_ms=DT_MS*len(run),
                observed_full_start_ms=physical_start,observed_full_duration_ms=last-physical_start+DT_MS,
                full_start_censored=int(start_idx==0 and all_frames[0]['raw_finger_contact']=='0'),
                recovery_ms=None if recovery is None else float(recovery['ms']),
                palm_loaded_steps=sum(float(r['palm_normal_N'])>=.02 for r in run),
                min_palm_load_N=min(float(r['palm_normal_N']) for r in run),
                onset_hold_rotation_deg=angle,score_onset_to_last_plus20_displacement_mm=displacement(onset),
                full_onset_to_last_plus20_displacement_mm=displacement(full_onset))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True);trials=[];episodes=[]
    for root in a.inputs:
        for trial in read(root/'trials.csv'):
            policy=trial['policy'];folder=root/('case_'+trial['case'])
            frames=read(folder/(policy+'_digits.csv'));motion=read(folder/(policy+'_motion.csv'))
            summary,gaps=summarize(frames,trial['held'])
            key={k:trial[k] for k in ('seed','case','profile','shape','policy','held')}
            details=[describe_gap(run,recovery,motion,frames) for run,recovery in gaps]
            full_max=max((x['observed_full_duration_ms'] for x in details),default=0.)
            full_censored=any(x['full_start_censored'] for x in details)
            summary['longest_observed_full_gap_ms']=full_max
            summary['full_start_censored']=int(full_censored)
            for limit in TOLERANCES:
                inside=summary[f'held_gap_le_{limit}ms']
                if inside==0 or full_max>limit:result=0
                elif full_censored:result=None
                else:result=inside
                summary[f'held_full_gap_le_{limit}ms']=result
            trials.append(dict(**key,**summary))
            for i,detail in enumerate(details):
                episodes.append(dict(**key,episode=i+1,**detail))
    if not trials:raise ValueError('No eligible trials')
    for name,rows in (('trials.csv',trials),('episodes.csv',episodes)):
        if not rows:continue
        with (a.output_dir/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('trials',len(trials),'strict checks passed',len(trials),'gap episodes',len(episodes))


if __name__=='__main__':main()
