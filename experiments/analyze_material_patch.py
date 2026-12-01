"""Summarize material-anchor tracking coverage without inferring slip class."""
import argparse
import csv
from pathlib import Path
from statistics import median


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def summarize(rows,start,end,group):
    selected=[r for r in rows if start<=float(r['ms'])<end and int(r['group'])==group]
    established=[r for r in selected if int(r['age_steps'])>=10]
    def med(name):
        return median(float(r[name]) for r in established) if established else None
    return dict(point_rows=len(selected),matched_rows=sum(int(r['matched']) for r in selected),
        loaded_steps=len({r['ms'] for r in selected}),established_rows=len(established),
        established_steps=len({r['ms'] for r in established}),
        max_age_steps=max((int(r['age_steps']) for r in selected),default=0),
        anchor_tangent_median_mm=med('anchor_tangent_mm'),
        object_migration_median_mm=med('object_migration_mm'),
        finger_migration_median_mm=med('finger_migration_mm'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=[]
    for root in a.inputs:
        for trial in read(root/'trials.csv'):
            path=root/(trial['policy']+'_patches.csv')
            rows=read(path) if path.exists() else []
            if len(rows)!=int(trial['patch_rows']):raise ValueError('Incomplete patch log')
            for start,end in ((600,800),(800,1000),(1000,1200),(1200,1400),(1400,1600)):
                for group in (-1,0,1,2,3):
                    out.append(dict(seed=trial['seed'],shape=trial['shape'],case=trial['case'],policy=trial['policy'],
                        held=trial['held'],start_ms=start,end_ms=end,group=group,
                        **summarize(rows,start,end,group)))
    if not out:raise ValueError('No trials')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)


if __name__=='__main__':main()
