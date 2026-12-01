"""Post-hoc contact-gap scoring sensitivity from archived simulation traces.

This does not modify the production held criterion, controller, or physics.
"""
import argparse
import csv
import math
from pathlib import Path

THRESHOLDS_MS = (0, 2, 4, 8, 10, 20)
DT_MS = 2


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader(); w.writerows(rows)


def gap_runs(frames, field):
    """Return contiguous zero-contact runs after 300 ms, in sample steps."""
    hold = [r for r in frames if float(r['ms']) >= 300-1e-6]
    if not hold:
        return []
    for a,b in zip(hold,hold[1:]):
        if abs(float(b['ms'])-float(a['ms'])-DT_MS)>1e-4:
            raise ValueError('Missing or irregular samples in hold window')
    gaps=[]; start=None; count=0
    for row in hold:
        if row[field] == '0':
            if start is None: start=float(row['ms'])
            count += 1
        elif start is not None:
            gaps.append((start, count)); start=None; count=0
    if start is not None: gaps.append((start,count))
    return gaps


def analyze(frames, field, accepted=True):
    gaps = gap_runs(frames,field)
    floor = any(r['floor']=='1' for r in frames)
    complete = float(frames[-1]['ms']) >= 2300-1e-4
    max_drift = max(float(r['drift_mm']) for r in frames)
    longest = max((count*DT_MS for _, count in gaps),default=0)
    # A floor hit is definitive; an otherwise truncated run has no final score.
    known = complete or floor
    scores = {t: int(accepted and not floor and max_drift<=25 and longest<=t)
              if known else None for t in THRESHOLDS_MS}
    return gaps, dict(complete=int(complete),floor=int(floor),max_drift_mm=max_drift,
                      longest_gap_ms=longest,gap_count=len(gaps),
                      **{f'held_gap_le_{t}ms':scores[t] for t in THRESHOLDS_MS})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--material-inputs',type=Path,nargs='+',required=True)
    p.add_argument('--long-inputs',type=Path,nargs='*',default=[])
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    cases=[];events=[]
    for kind, roots in (('material',args.material_inputs),('long',args.long_inputs)):
        for root in roots:
            for trial in read(root/'trials.csv'):
                policy=trial['policy']
                if policy not in (('shadow','active') if kind=='material' else ('original','active')):
                    continue
                case=trial['case']; shape=trial.get('shape','box'); seed=trial['seed']
                path=(root/f'{shape}_{case}_{policy}_frames.csv' if kind=='material'
                      else root/f'case_{case}'/f'{policy}_digits.csv')
                frames=read(path); field='finger' if kind=='material' else 'raw_finger_contact'
                accepted=trial.get('accepted','1')=='1'  # long audit contains accepted captures
                gaps,result=analyze(frames,field,accepted)
                historical=int(trial['held'])
                if result['held_gap_le_0ms'] is not None and result['held_gap_le_0ms'] != historical:
                    raise AssertionError(f'Original scoring mismatch: {path}')
                tags=dict(source=root.name,seed=seed,case=case,shape=shape,policy=policy,historical_held=historical)
                cases.append(dict(**tags,**result))
                for start,count in gaps:
                    end=start+(count-1)*DT_MS
                    subsequent=[r for r in frames if float(r['ms'])>end]
                    recovery=float(subsequent[0]['ms']) if subsequent and subsequent[0][field]=='1' else None
                    item=dict(**tags,start_ms=start,end_sample_ms=end,duration_ms=count*DT_MS,
                              right_censored=int(recovery is None),contact_recovers_ms=recovery,
                              followup_200ms_complete=0,
                              max_move_after_recovery_mm=None,floor_within_200ms=None)
                    if kind=='material' and recovery is not None:
                        ref=subsequent[0]
                        span=[r for r in subsequent if float(r['ms']) <= recovery+200+1e-5]
                        if float(span[-1]['ms']) >= recovery+200-1e-5:
                            keys=('x_mm','y_mm','z_mm')
                            item['followup_200ms_complete']=1
                            item['max_move_after_recovery_mm']=max(math.dist(
                                [float(r[k]) for k in keys],[float(ref[k]) for k in keys]) for r in span)
                            item['floor_within_200ms']=int(any(r['floor']=='1' for r in span))
                    events.append(item)
    write(args.output_dir/'cases.csv',cases);write(args.output_dir/'gap_events.csv',events)
    print(f'Analyzed {len(cases)} recorded branches and {len(events)} gap runs')
    for threshold in THRESHOLDS_MS:
        changed=[x for x in cases if x[f'held_gap_le_{threshold}ms'] is not None and
                 x[f'held_gap_le_{threshold}ms'] != x['historical_held']]
        print(f'{threshold} ms: {len(changed)} changed post-hoc classifications')


if __name__=='__main__':main()
