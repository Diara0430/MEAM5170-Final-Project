"""Run mobile integration unit tests and two fixed-timing regression fixtures."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import run


def main():
    team = Path(os.environ['MEAM_TEAM_ROOT']) if 'MEAM_TEAM_ROOT' in os.environ else run.repository(None)
    shared = json.loads((run.HERE / 'shared_files.json').read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory(prefix='meam_mobile_test_') as folder:
        runtime = Path(folder)
        shutil.copytree(run.HERE/'runtime', runtime, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for name, digest in shared['sha256'].items():
            target=runtime/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(run.shared_file(team,name,digest,shared['team_commit']))
        sys.path.insert(0,str(runtime))
        suite=unittest.defaultTestLoader.loadTestsFromNames(
            ['experiments.test_mobile_frames','experiments.test_mobile_integration','experiments.test_demo_timing','experiments.test_cart_deadline_stop','experiments.test_mobile_replan_base'])
        test_result=unittest.TextTestRunner(verbosity=2).run(suite)
        if not test_result.wasSuccessful():
            raise SystemExit(1)
        local_root=run.HERE.parents[1]
        expected=json.loads((local_root/'results/mobile_integration/fixed_mode_reference_fixtures.json').read_text())
        env=os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        for seed, reference in expected.items():
            output=runtime/f'regression_{seed}.json'
            subprocess.run([sys.executable,str(run.HERE/'run.py'),'--repo-root',str(team),'mobile','--seed',seed,'--shots','1',
                            '--timing','fixed','--output',str(output)],env=env,cwd=team,check=True)
            actual=json.loads(output.read_text(encoding='utf-8'))
            if actual['rows']!=reference['rows'] or actual['score']!=reference['score']:
                raise AssertionError(f'Fixed-timing default-off regression mismatch for seed {seed}')
            print(f'PASS fixed-timing default-off fixture {seed}',flush=True)


if __name__ == '__main__':
    main()
