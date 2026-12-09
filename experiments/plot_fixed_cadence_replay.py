"""Plot the completed fixed-command-period timestep diagnostic."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('folder', type=Path)
args = parser.parse_args()
with (args.folder / 'summary.csv').open(newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
conditions = sorted({(int(r['seed']), int(r['case'])) for r in rows})
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
for ax, (seed, case) in zip(axes.flat, conditions):
    for step in ('2', '1', '0.5'):
        path = args.folder / f'seed{seed}_case{case}' / f'replay_{step}ms.csv'
        with path.open(newline='', encoding='utf-8') as f:
            trace = list(csv.DictReader(f))
        ax.plot([float(r['time_from_snapshot_s']) for r in trace],
                [float(r['drift_max_mm']) for r in trace], label=f'{step} ms')
    ax.set_title(f'Seed {seed}, case {case}')
    ax.set_xlabel('Time after hold snapshot (s)')
    ax.set_ylabel('Maximum relative drift (mm)')
    ax.grid(alpha=.25)
axes.flat[0].legend(title='Physics step')
fig.suptitle('Hold-phase replay: fixed 2 ms command period')
fig.tight_layout()
fig.savefig(args.folder / 'fixed_cadence_drift.png', dpi=170)
