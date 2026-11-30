"""Audit the exact hold-scoring conditions from recorded digit traces."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))


def summarize(frames):
    if not frames:raise ValueError('Missing digit frames')
    def first(predicate):
        return next((float(r['ms']) for r in frames if predicate(r)),None)
    hold=[r for r in frames if float(r['ms'])>=300.-1e-7]
    return dict(last_recorded_ms=float(frames[-1]['ms']),
                floor_first_ms=first(lambda r:r['floor']=='1'),
                finger_gap_after_300_ms=first(lambda r:float(r['ms'])>=300.-1e-7 and r['raw_finger_contact']=='0'),
                first_drift_over25_ms=first(lambda r:float(r['ms'])>=300.-1e-7 and float(r['drift_mm'])>25.),
                max_hold_drift_mm=max((float(r['drift_mm']) for r in hold),default=None),
                scoring_window_complete=int(float(frames[-1]['ms'])>=2299.9))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[]
    for root in a.inputs:
        for trial in read(root/'trials.csv'):
            path=root/('case_'+trial['case'])/(trial['policy']+'_digits.csv')
            row=dict(run=root.name,seed=trial['seed'],case=trial['case'],profile=trial['profile'],
                     policy=trial['policy'],held=trial['held'],qualified=trial['qualified'])
            row.update(summarize(read(path)))
            rows.append(row)
    if not rows:raise ValueError('No trials')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('wrote',len(rows),'trial summaries')


if __name__=='__main__':main()
