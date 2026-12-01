"""Summarize existing dense catch traces; no re-simulation or learning.

Motion data use the step's pre-integration timestamp; frame data use its
post-integration timestamp. They are aligned by the supplied 2 ms timestep.
"""
import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GROUPS = ('palm', 'index', 'middle', 'ring', 'thumb')


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def numeric(row, name):
    value = row.get(name, '')
    return float(value) if value not in ('', None) else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, nargs='+', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--step-ms', type=float, default=2.)
    args = p.parse_args()
    if args.step_ms <= 0:
        p.error('--step-ms must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    windows, events = [], []
    for root in args.inputs:
        trials = read(root/'trials.csv')
        pair = {}
        for trial in trials:
            if trial['policy'] not in ('shadow', 'active'):
                continue
            shape, case, policy = trial['shape'], trial['case'], trial['policy']
            prefix = root/f'{shape}_{case}_{policy}'
            frames = read(Path(str(prefix)+'_frames.csv'))
            motion = read(Path(str(prefix)+'_motion.csv'))
            if len({r['ms'] for r in frames}) != len(frames):
                raise ValueError('Duplicate frame timestamps')
            # Timestamp alignment: observer and frame record opposite ends of
            # the same physics step, not two synchronous measurements.
            frame_by_ms = {round(float(r['ms']), 5): r for r in frames}
            paired = [(r, frame_by_ms.get(round(float(r['ms'])+args.step_ms, 5))) for r in motion]
            paired = [(m, f) for m, f in paired if f is not None]
            if not paired:
                raise ValueError('No aligned frame and motion samples')
            pair[policy] = (frames, motion)
            def first(predicate):
                return next((float(r['ms']) for r in frames if predicate(r)), None)
            events.append(dict(seed=trial['seed'], case=case, shape=shape, policy=policy,
                               held=trial['held'], qualified=trial['qualified'],
                               first_finger_gap_after300_ms=first(lambda r: float(r['ms']) >= 300 and r['finger']=='0'),
                               no_finger_steps_after300=sum(float(r['ms'])>=300 and r['finger']=='0' for r in frames),
                               first_drift_over25_ms=first(lambda r: float(r['drift_mm'])>25),
                               first_floor_ms=first(lambda r: r['floor']=='1'),
                               final_ms=frames[-1]['ms'], final_max_drift_mm=frames[-1]['drift_mm']))
            for start in range(600, 2200, 200):
                items = [(m, f) for m, f in paired if start <= float(f['ms']) < start+200]
                if not items:
                    continue
                result = dict(seed=trial['seed'],case=case,shape=shape,policy=policy,held=trial['held'],
                              start_ms=start,end_ms=start+200,aligned_steps=len(items),
                              median_max_drift_mm=median(float(f['drift_mm']) for _,f in items),
                              median_rotation_deg=median(float(f['rotation_deg']) for _,f in items if f['rotation_deg']),
                              finger_gap_steps=sum(f['finger']=='0' for _,f in items))
                for name in GROUPS:
                    result[name+'_normal_median_N'] = median(float(f[name+'_N']) for _,f in items)
                    speeds = [numeric(m, name+'_tangent_weighted_m_s') for m,_ in items]
                    speeds = [v for v in speeds if v is not None]
                    result[name+'_speed_loaded_median_m_s'] = median(speeds) if speeds else None
                    result[name+'_speed_loaded_steps'] = len(speeds)
                windows.append(result)
        if set(pair) != {'shadow','active'}:
            raise ValueError('Expected a paired shadow and active case')
        fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
        for policy, color in (('shadow','#296a9e'),('active','#dc7130')):
            frames, motion = pair[policy]
            t = [float(r['ms'])/1000 for r in frames]
            ax[0].plot(t,[float(r['drift_mm']) for r in frames],label=policy,color=color)
            ax[1].plot(t,[numeric(r,'rotation_deg') for r in frames],color=color)
            ax[2].plot(t,[float(r['middle_N']) for r in frames],color=color)
            tm = [(float(r['ms'])+args.step_ms)/1000 for r in motion]
            ax[3].plot(tm,[numeric(r,'middle_tangent_weighted_m_s') for r in motion],color=color)
        ax[0].axhline(25,color='gray',linestyle='--',linewidth=1,label='25 mm threshold')
        # Preserve spikes while keeping lower-force and low-speed periods legible.
        ax[2].set_yscale('symlog', linthresh=.1)
        ax[3].set_yscale('symlog', linthresh=.001)
        ax[2].set_ylim(bottom=0)
        ax[3].set_ylim(bottom=0)
        for a, label in zip(ax,('Max drift (mm)','Rotation (deg)','Middle normal (N)','Middle tangential\nspeed (m/s)')):
            a.set_ylabel(label); a.grid(alpha=.2); a.set_xlim(.3,2.3)
        ax[0].legend(loc='upper left'); ax[0].set_title(f'{shape.capitalize()} case {case}: recorded catch timeline')
        ax[-1].set_xlabel('Time after first contact (s)')
        fig.savefig(args.output_dir/f'{shape}_{case}_timeline.png',dpi=150)
        plt.close(fig)
    write(args.output_dir/'window_summary.csv',windows)
    write(args.output_dir/'events.csv',events)
    print(f'Wrote {len(windows)} window summaries and {len(events)} event rows')


if __name__ == '__main__':
    main()
