"""Run the presentation demonstrations against an isolated copy of the team model."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
COMMANDS = ('doctor', 'fixed', 'mobile', 'dual', 'shape', 'mobile-paired')


def repository(explicit):
    candidates = (explicit.resolve(),) if explicit else HERE.parents
    marker = Path('scene_setup/models/ufactory_xarm7/xarm7_nohand.xml')
    for path in candidates:
        if (path / marker).is_file():
            return path
    raise SystemExit('Run inside the full team checkout, or pass --repo-root PATH before the command.')


def canonical_bytes(data, name):
    return data if name.endswith('.stl') else data.replace(b'\r\n', b'\n')


def shared_file(root, name, expected, commit):
    source = root / name
    if source.is_file():
        data = canonical_bytes(source.read_bytes(), name)
        if hashlib.sha256(data).hexdigest() == expected:
            return data
    # A newer checkout may have edited a shared module. Read the cited commit
    # without changing branches or overwriting anyone's working files.
    try:
        original = subprocess.run(
            ['git', '-C', str(root), 'show', f'{commit}:{name}'],
            check=True, capture_output=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise SystemExit(f'Missing matching {name}. Use the team checkout containing {commit}.') from error
    data = canonical_bytes(original.stdout, name)
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f'Shared file failed its content check: {name}')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, help='Full team checkout, normally found automatically')
    parser.add_argument('command', choices=COMMANDS)
    parser.add_argument('options', nargs=argparse.REMAINDER, help='Arguments to the selected experiment')
    args = parser.parse_args()
    team = repository(args.repo_root)
    shared = json.loads((HERE / 'shared_files.json').read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory(prefix='meam5170_demo_') as folder:
        runtime = Path(folder)
        shutil.copytree(HERE / 'runtime', runtime, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for filename, digest in shared['sha256'].items():
            target = runtime / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(shared_file(team, filename, digest, shared['team_commit']))
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(runtime))
        if args.command == 'mobile-paired':
            output_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
            output_parser.add_argument('--output', type=Path, default=Path('results/mobile-paired.json'))
            destination, options = output_parser.parse_known_args(args.options)
            if not {'-h', '--help', '--plan-only', '--self-test'}.intersection(options):
                destination.output.parent.mkdir(parents=True, exist_ok=True)
            sys.argv = ['mobile-paired', *options, '--output', str(destination.output)]
            runpy.run_module('experiments.mobile_combined_poster_replication', run_name='__main__')
        else:
            sys.argv = ['meam517_catching', args.command, *args.options]
            runpy.run_module('meam517_catching', run_name='__main__')


if __name__ == '__main__':
    main()
