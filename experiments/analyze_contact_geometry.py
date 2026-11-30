"""Summarize logged simulated point contacts in fixed time windows."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def summarize(rows, start, end, group):
    selected=[r for r in rows if start <= float(r['ms']) < end and r['group']==group]
    if not selected:
        return dict(samples=0, impulse_Ns=0., mean_separating_m_s=None, mean_tangent_m_s=None,
                    mean_object_x_m=None,mean_object_y_m=None,mean_object_z_m=None)
    forces=[float(r['normal_N']) for r in selected]
    total=sum(forces)
    def weighted(key):
        return sum(f*float(r[key]) for f,r in zip(forces,selected))/total
    return dict(samples=len(selected), impulse_Ns=total*.002,
                mean_separating_m_s=weighted('separating_m_s'),mean_tangent_m_s=weighted('tangent_m_s'),
                mean_object_x_m=weighted('object_x_m'),mean_object_y_m=weighted('object_y_m'),
                mean_object_z_m=weighted('object_z_m'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); out=[]
    for root in a.inputs:
        for trial in read(root/'trials.csv'):
            path=root/('capture_'+trial['capture'])/(trial['policy']+'_contacts.csv')
            if not path.exists() and int(trial['contact_rows']) != 0:
                raise FileNotFoundError(f'Missing nonempty contact log: {path}')
            rows=read(path) if path.exists() else []
            if len(rows) != int(trial['contact_rows']):
                raise ValueError(f'Contact count does not match trial: {path}')
            for start,end in ((0,100),(100,180),(180,240),(240,300)):
                for group in ('index','middle','ring','thumb','palm'):
                    out.append(dict(scenario=root.name,capture=trial['capture'],policy=trial['policy'],
                                    held=trial['held'],start_ms=start,end_ms=end,group=group,
                                    **summarize(rows,start,end,group)))
    if not out: raise ValueError('No trial rows')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=out[0].keys());writer.writeheader();writer.writerows(out)
    print('wrote',len(out),'summaries')


if __name__=='__main__': main()

