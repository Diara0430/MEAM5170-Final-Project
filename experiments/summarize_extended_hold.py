"""Describe held failures in newly recorded paired throws, without ML."""
import argparse
import csv
import hashlib
from pathlib import Path
from experiments.finger_gap_sensitivity import analyze, read, write


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    details=[];pairs=[]
    for root in args.inputs:
        grouped={}
        for trial in read(root/'trials.csv'):
            grouped.setdefault((trial['seed'],trial['shape'],trial['case']),{})[trial['policy']]=trial
        for (seed,shape,case), policies in grouped.items():
            if set(policies)!={'shadow','active','shadow_repeat'}:
                raise ValueError(f'Incomplete paired trial: {seed} {shape} {case}')
            outputs={}
            for policy,trial in policies.items():
                file=root/f'{shape}_{case}_{policy}_frames.csv'
                if not file.exists():
                    if trial['first_contact_s'] or trial['held'] != '0':
                        raise ValueError(f'Missing expected contact frames: {file}')
                    item=dict(seed=seed,shape=shape,case=case,policy=policy,accepted=trial['accepted'],
                              held=trial['held'],qualified=trial['qualified'],first_contact_s='',
                              applied_steps=trial['applied_steps'],selection_ms=trial['selection_ms'],
                              first_finger_gap_ms=None,longest_gap_ms=None,first_floor_ms=None,
                              first_drift_over25_ms=None,final_recorded_ms=None,max_drift_mm=None,
                              scoring_window_complete=0)
                    outputs[policy]=(item,None);details.append(item)
                    continue
                frames=read(file)
                gaps,score=analyze(frames,'finger',accepted=trial['accepted']=='1')
                if score['held_gap_le_0ms'] is not None and score['held_gap_le_0ms']!=int(trial['held']):
                    raise ValueError(f'Held result does not match trace: {file}')
                def first(pred):
                    return next((float(r['ms']) for r in frames if pred(r)),None)
                item=dict(seed=seed,shape=shape,case=case,policy=policy,accepted=trial['accepted'],
                          held=trial['held'],qualified=trial['qualified'],first_contact_s=trial['first_contact_s'],
                          applied_steps=trial['applied_steps'],selection_ms=trial['selection_ms'],
                          first_finger_gap_ms=gaps[0][0] if gaps else None,
                          longest_gap_ms=score['longest_gap_ms'],first_floor_ms=first(lambda r:r['floor']=='1'),
                          first_drift_over25_ms=first(lambda r:float(r['drift_mm'])>25),
                          final_recorded_ms=frames[-1]['ms'],max_drift_mm=score['max_drift_mm'],
                          scoring_window_complete=score['complete'])
                outputs[policy]=(item,file);details.append(item)
            b,bfile=outputs['shadow'];a,_=outputs['active'];rr,rfile=outputs['shadow_repeat']
            pairs.append(dict(seed=seed,shape=shape,case=case,shadow_held=b['held'],active_held=a['held'],
                              shadow_qualified=b['qualified'],active_qualified=a['qualified'],
                              same_first_contact_time=(int(b['first_contact_s']==a['first_contact_s'])
                                                       if b['first_contact_s'] and a['first_contact_s'] else None),
                              both_no_contact=int(not b['first_contact_s'] and not a['first_contact_s']),
                              repeat_frame_hash_equal=(int(sha(bfile)==sha(rfile)) if bfile and rfile else None),
                              intervention_applied=int(int(a['applied_steps'])>0),
                              shadow_gap=int(b['first_finger_gap_ms'] is not None) if bfile else None,
                              active_gap=int(a['first_finger_gap_ms'] is not None) if a['first_contact_s'] else None,
                              shadow_floor=int(b['first_floor_ms'] is not None) if bfile else None,
                              active_floor=int(a['first_floor_ms'] is not None) if a['first_contact_s'] else None,
                              shadow_drift_over25=int(b['first_drift_over25_ms'] is not None) if bfile else None,
                              active_drift_over25=int(a['first_drift_over25_ms'] is not None) if a['first_contact_s'] else None))
    write(args.output_dir/'branches.csv',details);write(args.output_dir/'pairs.csv',pairs)
    for shape in sorted({r['shape'] for r in pairs}):
        rows=[r for r in pairs if r['shape']==shape]
        print(shape,'pairs',len(rows),'held shadow/active',sum(int(r['shadow_held']) for r in rows),
              '/',sum(int(r['active_held']) for r in rows),'repeat equal',sum(r['repeat_frame_hash_equal'] or 0 for r in rows),
              'same contact time',sum(r['same_first_contact_time'] or 0 for r in rows),flush=True)


if __name__=='__main__':main()
