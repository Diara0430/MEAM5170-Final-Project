"""Run the preregistered paired single-cart integration experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TEAM = Path(os.environ.get('MEAM_TEAM_ROOT', HERE))
OUT = HERE / 'runs' / 'mobile_integration'
PROFILES = ('calm', 'steady', 'gust', 'strong')
POLICIES = {
    'native': (),
    'wind': ('--wind-estimate',),
    'predictive': ('--predictive-contact',),
    'request': ('--base-request',),
    'all': ('--wind-estimate', '--predictive-contact', '--base-request'),
    'locked': ('--wind-estimate', '--predictive-contact', '--base-locked'),
}


def run_seed(seed, phase, chosen):
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', MEAM_TIMING='fixed')
    profiles = ('strong',) if phase in ('locked', 'deadline') else PROFILES
    policies = ('native', 'wind', 'predictive', 'request', 'all') if phase == 'development' else (
        ('locked', 'all') if phase == 'locked' else ('all',) if phase == 'deadline' else ('native', chosen))
    if len(set(policies)) != len(policies):
        raise ValueError('Confirmation comparator and candidate must differ')
    for profile in profiles:
        for policy in policies if seed % 2 else tuple(reversed(policies)):
            path = OUT / phase / f'{seed}_{profile}_{policy}.json'
            if path.exists():
                data = json.loads(path.read_text(encoding='utf-8'))
                if data['seed'] != seed or data['wind_profile'] != profile:
                    raise ValueError(f'Incompatible completed result {path}')
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(HERE/'presentation/code/run.py'), '--repo-root', str(TEAM),
                   'mobile', '--seed', str(seed), '--shots', '3', '--timing', 'fixed',
                   '--wind-profile', profile, '--integration-audit', '--output', str(path), *POLICIES[policy]]
            process = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
            if process.returncode:
                (path.with_suffix('.error.txt')).write_text(process.stdout+'\n'+process.stderr, encoding='utf-8')
                raise RuntimeError(f'{seed} {profile} {policy} failed: {process.stderr[-1000:]}')
            print(phase, seed, profile, policy, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('development', 'confirmation', 'locked', 'deadline'))
    p.add_argument('--candidate', choices=tuple(k for k in POLICIES if k not in ('native','locked')))
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    if a.phase == 'confirmation' and not a.candidate:
        p.error('confirmation requires the development-selected --candidate')
    seeds = range(44001, 44007) if a.phase == 'development' else range(45201, 45213)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_seed, seed, a.phase, a.candidate) for seed in seeds]
        for f in futures:
            f.result()


if __name__ == '__main__':
    main()
