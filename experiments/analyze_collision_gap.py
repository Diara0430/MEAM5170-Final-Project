"""Summarize first sampled loss of all loaded hand contacts and later load."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def event(gaps, digits):
    floor=next((float(r['ms']) for r in digits if r['floor']=='1'),None)
    # Gap timestamps are step-start; loaded/floor digit times are step-end (+2 ms).
    valid=[r for r in gaps if floor is None or float(r['ms'])+2 < floor-1e-8]
    first=next((i for i,r in enumerate(valid) if float(r['ms'])>=50. and int(r['loaded_mask'])==0),None)
    result=dict(first_floor_post_step_ms=floor,first_no_load_step_start_ms=None,
                next_loaded_step_start_ms=None,observation_end_step_start_ms=float(valid[-1]['ms']) if valid else None)
    if first is None:return result
    row=valid[first];result['first_no_load_step_start_ms']=float(row['ms'])
    for group in ('index','middle','ring','thumb','palm'):
        result[group+'_distance_mm']=float(row[group+'_distance_mm'])
        result[group+'_censored']=int(row[group+'_censored'])
    next_load=next((r for r in valid[first+1:] if int(r['loaded_mask'])!=0),None)
    if next_load:result['next_loaded_step_start_ms']=float(next_load['ms'])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[]
    for root in a.inputs:
        for trial in read(root/'trials.csv'):
            if trial['policy']=='original_repeat':continue
            folder=root/('case_'+trial['case']);policy=trial['policy']
            gaps=read(folder/(policy+'_gaps.csv'));digits=read(folder/(policy+'_digits.csv'))
            if len(gaps)!=int(trial['gap_rows']):raise ValueError('Gap file incomplete')
            found=event(gaps,digits)
            item={k:trial[k] for k in ('seed','case','profile','policy','held','qualified','first_state_max_abs_diff')}
            # Keep consistent columns even when no loss was observed.
            for key in ('first_floor_post_step_ms','first_no_load_step_start_ms','next_loaded_step_start_ms',
                        'observation_end_step_start_ms'):
                item[key]=found.get(key)
            for group in ('index','middle','ring','thumb','palm'):
                item[group+'_distance_mm']=found.get(group+'_distance_mm')
                item[group+'_censored']=found.get(group+'_censored')
            rows.append(item)
    if not rows:raise ValueError('No data')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('wrote',len(rows),'policy summaries')


if __name__=='__main__':main()
