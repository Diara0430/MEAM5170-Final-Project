"""Checkpointed, paired mobile deadline-guard study, one process per seed."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TEAM=Path(os.environ['MEAM_TEAM_ROOT'])
PROFILES=('calm','steady','gust','strong')
FLAGS={'baseline':('--wind-estimate','--predictive-contact','--base-request'),
       'guard':('--wind-estimate','--predictive-contact','--base-request','--base-deadline-guard')}
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--phase',choices=('development','confirmation'),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 allowed=range(44001,44007) if a.phase=='development' else range(874201,874213)
 if a.seed not in allowed:raise ValueError('Unregistered seed')
 env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MEAM_TIMING='fixed')
 for wind in PROFILES:
  for policy in (('baseline','guard') if a.seed%2 else ('guard','baseline')):
   path=a.output/f'{a.seed}_{wind}_{policy}.json';path.parent.mkdir(parents=True,exist_ok=True)
   if path.exists():
    data=json.loads(path.read_text(encoding='utf-8'))
    if data['seed']!=a.seed or data['wind_profile']!=wind or bool(data.get('base_deadline_guard',False))!=(policy=='guard'):raise ValueError('Invalid checkpoint')
    continue
   cmd=[sys.executable,str(ROOT/'presentation/code/run.py'),'--repo-root',str(TEAM),'mobile','--seed',str(a.seed),'--shots','3','--timing','fixed','--wind-profile',wind,'--integration-audit',*FLAGS[policy],'--output',str(path)]
   process=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
   if process.returncode:
    path.with_suffix('.error.txt').write_text(process.stdout+'\n'+process.stderr,encoding='utf-8');raise RuntimeError(f'{wind} {policy} failed')
   print(a.phase,a.seed,wind,policy,flush=True)
if __name__=='__main__':main()
