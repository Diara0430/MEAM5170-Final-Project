"""Summarize sampled contact-relative tangential motion around tilt selection."""
import argparse
import csv
from pathlib import Path
from statistics import median

DT_MS=2.
GROUPS=('index','middle','ring','thumb','palm')


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def summarize(rows,group,start,end):
    window=[r for r in rows if start<=float(r['ms'])<end]
    for left,right in zip(window,window[1:]):
        if abs(float(right['ms'])-float(left['ms'])-DT_MS)>1e-5:
            raise ValueError('Contact dynamics must be sampled at every 2 ms step')
    speeds=[float(r[group+'_tangent_weighted_m_s']) for r in window
            if r[group+'_tangent_weighted_m_s'] not in ('','None')]
    ratios=[float(r[group+'_friction_ratio_max']) for r in window
            if r[group+'_friction_ratio_max'] not in ('','None')]
    # 逐步接触力加权速度积分；接触点可能切换，不等同于单个材料点滑移距离。
    exposure=sum(speeds)*DT_MS
    return dict(expected_steps=round((end-start)/DT_MS),sampled_steps=len(window),
                loaded_steps=len(speeds),weighted_tangent_exposure_mm=exposure,
                weighted_speed_median_mm_s=1000*median(speeds) if speeds else None,
                eligible_ratio_steps=len(ratios),
                ratio_at_least_09_steps=sum(x>=.9 for x in ratios))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    summaries=[];coverage=[]
    for root in a.inputs:
        for trial in read(root/'trials.csv'):
            row={k:trial[k] for k in ('seed','shape','case','policy','held','qualified','selection_ms','applied_steps')}
            coverage.append(row)
            if trial['selection_ms'] in ('','None'):continue
            selection=float(trial['selection_ms'])
            path=root/f"{trial['shape']}_{trial['case']}_{trial['policy']}_motion.csv"
            motion=read(path)
            for name,lo,hi in (('before',-200,0),('first200',0,200),('later400',200,600)):
                for group in GROUPS:
                    summaries.append(dict(**row,window=name,start_ms=selection+lo,end_ms=selection+hi,group=group,
                        **summarize(motion,group,selection+lo,selection+hi)))
    for name,rows in (('coverage',coverage),('windows',summaries)):
        if not rows:continue
        with (a.output_dir/(name+'.csv')).open('w',newline='',encoding='utf-8') as stream:
            w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('branches',len(coverage),'with_selection',sum(r['selection_ms'] not in ('','None') for r in coverage),
          'windows',len(summaries))


if __name__=='__main__':main()
