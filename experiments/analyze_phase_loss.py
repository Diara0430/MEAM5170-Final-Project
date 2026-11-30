"""Summarize per-step matched phase-feedback contact and actuation traces."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def save(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def peak(rows,field,limit):
    usable=[x for x in rows if x[field] not in ('','None') and float(x['ms'])<=limit+1e-8]
    if not usable:return None,None
    r=max(usable,key=lambda x:abs(float(x[field])))
    return abs(float(r[field])),float(r['ms'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    trials=read(a.input_dir/'trials.csv');events=[]
    for r in trials:
        folder=a.input_dir/f"capture_{r['capture']}";policy=r['policy']
        digits=read(folder/f'{policy}_digit.csv');joints=read(folder/f'{policy}_joints.csv')
        motion=read(folder/f'{policy}_tangential.csv')
        stable=[float(x['ms']) for x in digits if x['stable_opposed']=='1' and float(x['ms'])<=800.]
        first300=[x for x in digits if float(x['ms'])<=300.+1e-8]
        dt=2.0 if len(digits)<2 else float(digits[1]['ms'])-float(digits[0]['ms'])
        item=dict(seed=r['seed'],case=r['case'],profile=r['profile'],capture=r['capture'],policy=policy,
            held=r['held'],floor_s=r['floor_s'],first_contact_s=r['first_contact_s'],
            first_stable_opposition_ms=min(stable,default=None),last_stable_opposition_ms=max(stable,default=None),
            stable_opposition_total_first300_ms=dt*sum(x['stable_opposed']=='1' for x in first300),
            last_loaded_within_800_ms=r['last_loaded_within_800_ms'],
            first_gap_after_300_ms=r['first_finger_gap_after_300_ms'],
            first_state_max_abs_diff=r['first_state_max_abs_diff'],deadline_misses=r['deadline_misses'])
        for group in ('index','middle','ring','thumb','palm'):
            items=[float(x['ms']) for x in motion if x[group+'_contacts']!='0' and float(x['ms'])<=800.]
            item[group+'_last_loaded_step_start_ms']=max(items,default=None)
        for group in ('middle','ring'):
            for suffix,column in (('peak_actual_speed_rad_s',group+'_v_rad_s'),('peak_actuation_Nm',group+'_actuation_Nm')):
                value,time=peak(joints,column,300.)
                item[group+'_'+suffix]=value;item[group+'_'+suffix+'_ms']=time
            value,time=peak(motion,group+'_tangent_max_m_s',300.)
            item[group+'_peak_tangent_m_s']=value;item[group+'_peak_tangent_step_start_ms']=time
        events.append(item)
    save(a.output_dir/'events.csv',events)
    pairs=[]
    for capture in sorted(set(r['capture'] for r in events),key=int):
        group={r['policy']:r for r in events if r['capture']==capture}
        original=group['original'];active=group['active'];shadow=group['shadow'];repeat=group['original_repeat']
        pairs.append(dict(seed=original['seed'],case=original['case'],profile=original['profile'],capture=capture,
            original_held=original['held'],shadow_held=shadow['held'],active_held=active['held'],repeat_held=repeat['held'],
            original_first_stable_ms=original['first_stable_opposition_ms'],active_first_stable_ms=active['first_stable_opposition_ms'],
            original_last_load_ms=original['last_loaded_within_800_ms'],active_last_load_ms=active['last_loaded_within_800_ms'],
            active_floor_s=active['floor_s'],regression=int(original['held']=='1' and active['held']=='0'),
            shadow_disagrees=int(original['held']!=shadow['held']),repeat_disagrees=int(original['held']!=repeat['held'])))
    save(a.output_dir/'pairs.csv',pairs)
    print('matched captures',len(pairs),'regressions',sum(x['regression'] for x in pairs),
          'shadow disagreements',sum(x['shadow_disagrees'] for x in pairs),
          'repeat disagreements',sum(x['repeat_disagrees'] for x in pairs),flush=True)


if __name__=='__main__':main()
