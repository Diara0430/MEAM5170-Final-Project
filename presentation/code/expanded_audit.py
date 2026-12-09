"""Serial seeded and repeated catching audit; preserve outcomes and logs."""
import argparse, csv, hashlib, json, os, platform, random, subprocess, sys, time
from importlib import metadata
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,required=True)
parser.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--ball-seeds',nargs='+',type=int,default=list(range(16821,16826)))
parser.add_argument('--box-seeds',nargs='+',type=int,default=list(range(21041,21046)))
parser.add_argument('--box-cases',nargs='+',type=int,default=[0,1])
parser.add_argument('--repeats',type=int,default=2)
args=parser.parse_args()
if args.repeats<1 or min(args.ball_seeds+args.box_seeds+args.box_cases)<0 or len(set(args.ball_seeds))!=len(args.ball_seeds) or len(set(args.box_seeds))!=len(args.box_seeds) or len(set(args.box_cases))!=len(args.box_cases):
    parser.error('Use positive repeats and unique nonnegative seeds and cases.')
repo=args.repo_root.resolve()
runner=repo/'presentation'/'code'/'run.py'
out=args.output_dir.resolve()
out.mkdir(exist_ok=False)
env = os.environ.copy()
env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
versions = {name: metadata.version(name) for name in ('numpy','scipy','mujoco','osqp')}
ball_seeds=args.ball_seeds; box_seeds=args.box_seeds; cases=args.box_cases
fixtures = [('ball', seed, None) for seed in ball_seeds]+[('box', seed, case) for seed in box_seeds for case in cases]
random.Random(5170).shuffle(fixtures)
info=dict(python=sys.version, platform=platform.platform(), packages=versions, repeats=args.repeats,
          ball_seeds=ball_seeds,box_seeds=box_seeds,box_cases=cases, schedule_shuffle_seed=5170,
          note='Serial repeated fixtures. Measured deadlines can change with machine load.',
          threads={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
          runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest())
(out/'metadata.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
fields=['order','task','seed','case','repeat','exit_code','elapsed_s','touched','held','qualified',
        'plans','qp_calls','qp_overruns','deadline_misses','peak_speed','peak_accel','close_s',
        'first_contact_s','floor_before_next','detached_before_next','tactile_reason','json_path','log_path']
with (out/'trials.csv').open('x',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();n=0
    for rep in range(1,args.repeats+1):
        for task,seed,case in fixtures:
            n+=1
            stem=f'{task}_{seed}_case{case if case is not None else "none"}_rep{rep}'
            dest=out/(stem+'.json');log=out/(stem+'.log')
            flags=['fixed','--shots','1'] if task=='ball' else ['shape','--object','box','--cases',str(case)]
            cmd=[sys.executable,'-B',str(runner),*flags,'--seed',str(seed),'--output',str(dest)]
            started=time.perf_counter()
            proc=subprocess.run(cmd,cwd=out,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
            elapsed=time.perf_counter()-started
            log.write_text('STDOUT\n'+proc.stdout+'\nSTDERR\n'+proc.stderr,encoding='utf-8')
            row=dict(order=n,task=task,seed=seed,case=case,repeat=rep,exit_code=proc.returncode,
                     elapsed_s=round(elapsed,3),json_path=dest.name,log_path=log.name)
            if proc.returncode==0:
                result=json.loads(dest.read_text(encoding='utf-8'));trial=result['rows'][0];score=result['score']
                row.update(touched=score['touched'],held=score['held'],qualified=score['qualified'],
                           plans=trial.get('plans',trial.get('plans_applied')),qp_calls=trial.get('qp_calls'),
                           qp_overruns=trial.get('qp_overruns'),deadline_misses=trial.get('arm_deadline_misses',trial.get('deadline_misses')),
                           peak_speed=trial.get('peak_speed'),peak_accel=trial.get('peak_accel'),close_s=trial.get('close_s'),
                           first_contact_s=trial.get('first_contact_s',trial.get('contact_s')),
                           floor_before_next=trial.get('floor_before_next'),detached_before_next=trial.get('detached_before_next'),
                           tactile_reason=(trial.get('tactile_fallback') or {}).get('reason'))
            writer.writerow(row);f.flush()
            print(f"{n}/{len(fixtures)*args.repeats} {task} seed={seed} case={case} rep={rep} exit={proc.returncode} held={row.get('held')} qualified={row.get('qualified')} plans={row.get('plans')}",flush=True)
