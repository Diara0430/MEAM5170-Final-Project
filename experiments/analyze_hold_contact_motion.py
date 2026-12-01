"""Summarize recorded post-catch contact and relative motion in fixed windows."""
import argparse
import csv
from pathlib import Path
from statistics import median


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def summarize(motion,points,frames,start,end,group='middle',group_id=1):
    selected=[r for r in motion if start<=float(r['ms'])<end]
    loaded=[r for r in selected if r[group+'_tangent_weighted_m_s'] not in ('','None')]
    point_rows=[r for r in points if start<=float(r['ms'])<end and int(r['group'])==group_id]
    # 动力学采样为步前时刻，位姿记录是步后时刻，差一个 2 ms 物理步。
    pose=[r for r in frames if start<=float(r['ms'])-2.<end and r['rotation_deg'] not in ('','None')]
    return dict(sample_count=len(selected),loaded_samples=len(loaded),point_rows=len(point_rows),
        tangent_median_mm_s=1000*median(float(r[group+'_tangent_weighted_m_s']) for r in loaded) if loaded else None,
        point_z_median_mm=median(float(r['obj_z_mm']) for r in point_rows) if point_rows else None,
        max_relative_rotation_deg=max(float(r['rotation_deg']) for r in pose) if pose else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=[]
    for root in a.inputs:
        for trial in read(root/'trials.csv'):
            prefix=f"{trial['shape']}_{trial['case']}_{trial['policy']}"
            paths=[root/(prefix+suffix) for suffix in ('_motion.csv','_points.csv','_frames.csv')]
            if not all(path.exists() for path in paths):raise FileNotFoundError(prefix)
            motion,points,frames=(read(path) for path in paths)
            for start,end in ((600,800),(800,1050),(1050,1200),(1200,1600)):
                out.append(dict(seed=trial['seed'],shape=trial['shape'],case=trial['case'],policy=trial['policy'],
                    held=trial['held'],start_ms=start,end_ms=end,**summarize(motion,points,frames,start,end)))
    if not out:raise ValueError('No trials')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    print('summarized',len(out),'windows')


if __name__=='__main__':main()
