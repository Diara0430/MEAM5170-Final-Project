"""Analyze full-horizon recorded cuboid contacts without re-simulation."""
import argparse
import csv
from pathlib import Path
from statistics import median

GROUPS=('index','middle','ring','thumb','palm')


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def save(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def weighted_speed(row):
    pairs=[]
    for g in GROUPS:
        force=float(row[g+'_normal_N']);value=row[g+'_tangent_weighted_m_s']
        if force>0 and value not in ('',None):pairs.append((force,float(value)))
    return None if not pairs else sum(f*v for f,v in pairs)/sum(f for f,_ in pairs)


def analyze(trial,digits,motion,joints,dt_ms=2.):
    if not digits or not motion or not joints:raise ValueError('Incomplete branch trace')
    times={round(float(x['ms']),5) for x in digits}
    if any(round(float(x['ms'])+dt_ms,5) not in times for x in motion):
        raise ValueError('Contact motion and post-step frames are misaligned')
    hold=[x for x in digits if 300-1e-7<=float(x['ms'])<=2300+1e-7]
    if not hold:raise ValueError('Missing hold window')
    floor=any(x['floor']=='1' for x in digits)
    complete=float(digits[-1]['ms'])>=2300-1e-6
    max_drift=max(float(x['drift_mm']) for x in digits)
    gaps=sum(x['raw_finger_contact']=='0' for x in hold)
    if not floor and not complete:raise ValueError('Incomplete no-floor branch')
    expected=int(trial['accepted']=='1' and not floor and gaps==0 and max_drift<=25.)
    if expected!=int(trial['held']):raise AssertionError('Trace disagrees with stored strict hold verdict')
    first_cross=next((float(x['ms']) for x in hold if float(x['drift_mm'])>25.),None)
    reference=next((x for x in joints if float(x['ms'])>=300-1e-6),None)
    if reference is None:raise ValueError('Missing post-settling object pose')
    end=joints[-1]
    entry=dict(capture=trial['capture'],policy=trial['policy'],held=int(trial['held']),qualified=int(trial['qualified']),
               first_contact_s=float(trial['first_contact_s']),first_state_max_abs_diff=float(trial['first_state_max_abs_diff']),
               max_drift_mm=max_drift,first_drift_over25_ms=first_cross,finger_gap_steps=gaps,floor=int(floor),
               opposition_fraction=sum(x['stable_opposed']=='1' for x in hold)/len(hold),
               final_rotation_deg=None if end['hold_rotation_deg']=='' else float(end['hold_rotation_deg']),
               deadline_misses=int(trial['deadline_misses']))
    for c in 'xyz':entry['object_delta_'+c+'_mm']=float(end['obj_palm_'+c+'_mm'])-float(reference['obj_palm_'+c+'_mm'])
    windows=[]
    for lo,hi in ((300,1300),(1300,2300)):
        di=[x for x in digits if lo<=float(x['ms'])<hi]
        mt=[x for x in motion if lo<=float(x['ms'])+dt_ms<hi]
        speeds=[v for x in mt if (v:=weighted_speed(x)) is not None]
        win=dict(capture=trial['capture'],policy=trial['policy'],held=int(trial['held']),start_ms=lo,end_ms=hi,
                 digit_frames=len(di),loaded_motion_frames=len(speeds),
                 median_weighted_tangent_mm_s=None if not speeds else 1000*median(speeds))
        for g in GROUPS:
            win[g+'_median_normal_N']=median(float(x[g+'_normal_N']) for x in di) if di else None
            ratios=[float(x[g+'_friction_ratio_max']) for x in mt if x[g+'_friction_ratio_max'] not in ('',None)]
            win[g+'_ratio_samples']=len(ratios)
            win[g+'_median_friction_ratio']=median(ratios) if ratios else None
            win[g+'_ratio_at_least_095_fraction']=sum(x>=.95 for x in ratios)/len(ratios) if ratios else None
        windows.append(win)
    return entry,windows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    summary=[];windows=[]
    for trial in read(a.input_dir/'trials.csv'):
        folder=a.input_dir/('capture_'+trial['capture']);policy=trial['policy']
        entry,details=analyze(trial,read(folder/f'{policy}_digits.csv'),read(folder/f'{policy}_tangential.csv'),
                              read(folder/f'{policy}_joints.csv'))
        summary.append(entry);windows.extend(details)
    save(a.output_dir/'summary.csv',summary);save(a.output_dir/'windows.csv',windows)
    print(f'Validated {len(summary)} branches against original hold verdicts.')


if __name__=='__main__':main()
