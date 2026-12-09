"""Repeat seeded presentation demos serially and save auditable raw results."""
import argparse
import csv
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New directory for CSV, metadata, raw JSON and logs')
    parser.add_argument('--repo-root', type=Path, help='Full team checkout; normally found automatically')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--ball-seed', type=int, default=16821)
    parser.add_argument('--box-seed', type=int, default=21041)
    parser.add_argument('--timing', choices=('measured', 'fixed'), default='measured')
    parser.add_argument('--fast-demo', action='store_true')
    args = parser.parse_args()
    if args.repeats < 1 or min(args.ball_seed, args.box_seed) < 0:
        parser.error('repeats must be positive and seeds must be nonnegative')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    runner = Path(__file__).resolve().with_name('run.py')
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', MEAM_TIMING=args.timing)
    versions = {}
    for package in ('numpy', 'scipy', 'mujoco', 'osqp'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    info = dict(python=sys.version, platform=platform.platform(), packages=versions,
                repeats=args.repeats, ball_seed=args.ball_seed, box_seed=args.box_seed, timing=args.timing, fast_demo=args.fast_demo,
                threading={'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
                note='Serial repeated identical fixtures; fixed timing does not establish real-time feasibility.')
    (out / 'metadata.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    fields = ['task', 'seed', 'repeat', 'exit_code', 'elapsed_s', 'touched', 'held', 'qualified',
              'plans', 'qp_calls', 'qp_overruns', 'deadline_misses', 'peak_speed', 'peak_accel',
              'close_s', 'first_contact_s', 'floor_before_next', 'detached_before_next',
              'tactile_reason', 'json_path', 'log_path']
    failures = 0
    with (out / 'trials.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for rep in range(1, args.repeats + 1):
            trials = [('ball', args.ball_seed, ['fixed', '--shots', '1']),
                      ('box', args.box_seed, ['shape', '--object', 'box', '--cases', '0'])]
            for task, seed, flags in trials:
                dest, log = out / f'{task}_{rep:02}.json', out / f'{task}_{rep:02}.log'
                repo_arg = ['--repo-root', str(args.repo_root.resolve())] if args.repo_root else []
                command = [sys.executable, '-B', str(runner), *repo_arg, *flags, '--seed', str(seed), '--timing', args.timing, '--output', str(dest)]
                if args.fast_demo:
                    command.append('--fast-demo')
                start = time.perf_counter()
                proc = subprocess.run(command, cwd=out, env=env, capture_output=True, text=True,
                                      encoding='utf-8', errors='replace')
                elapsed = time.perf_counter() - start
                log.write_text('STDOUT\n' + proc.stdout + '\nSTDERR\n' + proc.stderr, encoding='utf-8')
                row = dict(task=task, seed=seed, repeat=rep, exit_code=proc.returncode,
                           elapsed_s=round(elapsed, 3), json_path=dest.name, log_path=log.name)
                if proc.returncode == 0:
                    result = json.loads(dest.read_text(encoding='utf-8'))
                    trial, score = result['rows'][0], result['score']
                    row.update(touched=score['touched'], held=score['held'], qualified=score['qualified'],
                               plans=trial.get('plans', trial.get('plans_applied')),
                               qp_calls=trial.get('qp_calls'), qp_overruns=trial.get('qp_overruns'),
                               deadline_misses=trial.get('arm_deadline_misses', trial.get('deadline_misses')),
                               peak_speed=trial.get('peak_speed'), peak_accel=trial.get('peak_accel'),
                               close_s=trial.get('close_s'), first_contact_s=trial.get('first_contact_s', trial.get('contact_s')),
                               floor_before_next=trial.get('floor_before_next'), detached_before_next=trial.get('detached_before_next'),
                               tactile_reason=(trial.get('tactile_fallback') or {}).get('reason'))
                else:
                    failures += 1
                writer.writerow(row)
                stream.flush()
                print(f"{task} {rep}/{args.repeats}: exit={proc.returncode}, held={row.get('held')}, "
                      f"qualified={row.get('qualified')}, plans={row.get('plans')}", flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
