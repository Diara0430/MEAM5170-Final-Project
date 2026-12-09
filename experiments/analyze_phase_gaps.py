"""Post-hoc contact-gap sensitivity for sparse change-preserving phase traces.

No simulated trajectory, controller, or official held rule is changed.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

THRESHOLDS=(0,2,4,6,10,20)
STEP_MS=2


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def expand_contact(rows):
    """Expand regular samples plus every contact/floor transition onto the 2 ms grid."""
    if not rows:raise ValueError('No contact trace')
    data=sorted(rows,key=lambda r:float(r['ms']))
    times=[float(x['ms']) for x in data]
    if len(set(times))!=len(times):raise ValueError('Duplicate timestamps')
    if any(abs(t/STEP_MS-round(t/STEP_MS))>1e-5 for t in times):raise ValueError('Timestamp off physics grid')
    if any((b-a)>10.00001 for a,b in zip(times,times[1:])):raise ValueError('Trace interval exceeds 10 ms')
    if times[0]>300 or times[-1]<300:raise ValueError('No observed hold-window start')
    end=min(2300,int(round(times[-1])))
    current=0;series=[]
    for ms in range(300,end+1,STEP_MS):
        while current+1<len(data) and times[current+1]<=ms+1e-7:current+=1
        row=data[current]
        if row['raw_finger_contact'] not in ('0','1') or row['floor'] not in ('0','1'):
            raise ValueError('Invalid binary state')
        series.append((ms,int(row['raw_finger_contact']),int(row['floor'])))
    return series,times[-1]>=2299.999


def runs(series):
    result=[];start=None
    for t,finger,_ in series:
        if not finger and start is None:start=t
        elif finger and start is not None:
            result.append((start,t-start,t));start=None
    if start is not None:
        result.append((start,series[-1][0]+STEP_MS-start,None))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',nargs='+',required=True,type=Path,help='Phase audit directories')
    p.add_argument('--output-dir',required=True,type=Path)
    args=p.parse_args();dest=args.output_dir;dest.mkdir(parents=True,exist_ok=False)
    trials=[];episodes=[]
    for root in args.inputs:
        tags=root.name
        traces=defaultdict(list)
        for frame in read(root/'contacts.csv'):
            key=(frame['seed'],frame['case'],frame['profile'],frame['policy']);traces[key].append(frame)
        for row in read(root/'trials.csv'):
            if row['policy']=='captured':continue
            key=(row['seed'],row['scenario'],row['profile'],row['policy'])
            series,complete=expand_contact(traces[key]);gaps=runs(series)
            floor=bool(row['floor_s']) or any(x[2] for x in series)
            drift=float(row['drift_mm']);accepted=int(row['accepted'])
            longest=max((x[1] for x in gaps),default=0)
            # With a floor hit the score is known; an uncompleted no-floor trace is not.
            known=complete or floor
            scoring={f'gap_le_{limit}ms':int(accepted and not floor and drift<=25 and longest<=limit) if known else None for limit in THRESHOLDS}
            if scoring['gap_le_0ms'] is None or scoring['gap_le_0ms']!=int(row['held']):
                raise ValueError(f'Strict held mismatch/incomplete: {tags} {key} score={scoring["gap_le_0ms"]} recorded={row["held"]}')
            entry=dict(source=tags,seed=key[0],case=key[1],profile=key[2],policy=key[3],
                       held=row['held'],qualified=row['qualified'],complete=int(complete),floor=int(floor),
                       drift_mm=drift,gap_count=len(gaps),longest_gap_ms=longest,**scoring)
            trials.append(entry)
            for start,duration,recovery in gaps:
                episodes.append(dict(source=tags,seed=key[0],case=key[1],profile=key[2],policy=key[3],
                                     start_ms=start,duration_ms=duration,recovery_ms=recovery))
    write(dest/'trials.csv',trials);write(dest/'gaps.csv',episodes)
    for source in sorted({r['source'] for r in trials}):
        for policy in ('original','original_repeat','shadow','active'):
            group=[r for r in trials if r['source']==source and r['policy']==policy]
            if not group:continue
            print(source,policy,'n',len(group),'held',sum(int(x['held']) for x in group),
                  'changed_4ms',sum(x['gap_le_4ms']!=int(x['held']) for x in group),
                  'changed_20ms',sum(x['gap_le_20ms']!=int(x['held']) for x in group))
    print('Strict scores verified:',len(trials),'gap episodes:',len(episodes))


if __name__=='__main__':main()
