"""Analyze scheduled slots and measured cart state in paired guard sequences."""
import argparse,csv,json,math
from pathlib import Path
from experiments.wind_profiles import mcnemar_exact
PROFILES=('calm','steady','gust','strong')
def write(path,rows):
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sample(row,policy,deadline_kind):
 src=row.get('base_guard_samples',[]) if policy=='guard' else row.get('base_requests',[])
 actual=row.get('actual_crossing_s');sampled=None
 if deadline_kind=='actual' and (actual is None or (row.get('contact_s') is not None and actual >= row['contact_s']-1e-9)):return None
 for r in src:
  deadline=(actual-.15 if actual is not None else None) if deadline_kind=='actual' else r['crossing_s']-.15
  if deadline is not None and 0<=r['time_s']-deadline<=.025:
   sampled=r;break
 if sampled is None:return None
 speed=sampled['speed_m_s'] if policy=='guard' else sampled['cart_speed_m_s']
 pos=sampled['position'] if policy=='guard' else sampled['cart_position']
 goals=[r.get('commanded_goal') for r in row.get('base_requests',[]) if r.get('commanded_goal') is not None and r['time_s'] <= sampled['time_s']+1e-9]
 goal=goals[-1] if goals else None
 return dict(speed=float(speed),goal_error=None if goal is None else math.dist(pos,goal),time=sampled['time_s'])
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=('development','confirmation'),required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 seeds=range(44001,44007) if a.phase=='development' else range(874201,874213);rows=[];timings=[]
 for seed in seeds:
  for wind in PROFILES:
   records={}
   for policy in ('baseline','guard'):
    path=a.input/f'{seed}_{wind}_{policy}.json';r=json.loads(path.read_text(encoding='utf-8'))
    if r['seed']!=seed or r['wind_profile']!=wind or bool(r.get('base_deadline_guard',False))!=(policy=='guard'):raise ValueError(f'Wrong metadata {path}')
    records[policy]=r
   if records['baseline']['world_launchers']!=records['guard']['world_launchers']:raise ValueError('Launchers differ')
   for policy,r in records.items():
    slots={int(x['shot']):x for x in r['rows']}
    if len(slots)!=len(r['rows']) or any(k not in (1,2,3) for k in slots):raise ValueError('Invalid shots')
    for shot in (1,2,3):
     item=slots.get(shot);line=dict(seed=seed,wind=wind,policy=policy,shot=shot,launched=int(item is not None),held=0,qualified=0,contacted=0,guard_abort=0,guard_reference_feasible='',actual_crossing_s='',predicted_sample_s='',predicted_speed_m_s='',predicted_goal_error_m='',actual_sample_s='',actual_speed_m_s='',actual_goal_error_m='')
     if item is not None:
      events=item.get('base_guard_events',[]);line.update(held=int(item['held']),qualified=int(item['qualified']),contacted=int(item['contact_s'] is not None),guard_abort=int(bool(events)),guard_reference_feasible=events[0]['reference_feasible'] if events else '',actual_crossing_s=item.get('actual_crossing_s') or '')
      for kind in ('predicted','actual'):
       s=sample(item,policy,kind)
       if s:line.update({f'{kind}_sample_s':s['time'],f'{kind}_speed_m_s':s['speed'],f'{kind}_goal_error_m':s['goal_error'] if s['goal_error'] is not None else ''})
      for t in item.get('solver_times',[]):timings.append(dict(seed=seed,wind=wind,policy=policy,shot=shot,cpu_ms=t['cpu_ms'],wall_ms=t['wall_ms']))
     rows.append(line)
 summary=[];paired=[]
 for wind in PROFILES:
  for policy in ('baseline','guard'):
   rr=[r for r in rows if r['wind']==wind and r['policy']==policy];entry=dict(wind=wind,policy=policy,n=len(rr),launched=sum(r['launched'] for r in rr),contacted=sum(r['contacted'] for r in rr),held=sum(r['held'] for r in rr),qualified=sum(r['qualified'] for r in rr),abort=sum(r['guard_abort'] for r in rr))
   for k in ('predicted','actual'):
    observed=[r for r in rr if r[f'{k}_speed_m_s']!=''];entry[f'{k}_speed_sample_n']=len(observed);entry[f'{k}_speed_le_002']=sum(r[f'{k}_speed_m_s']<=.02 for r in observed)
   summary.append(entry)
  b={(r['seed'],r['shot']):r for r in rows if r['wind']==wind and r['policy']=='baseline'};g={(r['seed'],r['shot']):r for r in rows if r['wind']==wind and r['policy']=='guard'}
  if set(b)!=set(g):raise ValueError('Missing paired slots')
  for outcome in ('held','qualified'):
   lost=sum(b[k][outcome] and not g[k][outcome] for k in b);gained=sum(g[k][outcome] and not b[k][outcome] for k in b)
   paired.append(dict(wind=wind,outcome=outcome,n=len(b),baseline=sum(r[outcome] for r in b.values()),guard=sum(r[outcome] for r in g.values()),baseline_only=lost,guard_only=gained,p_unadjusted=mcnemar_exact(lost,gained)))
 a.output.mkdir(parents=True,exist_ok=False)
 for name,data in (('trials.csv',rows),('summary.csv',summary),('paired.csv',paired)) :write(a.output/name,data)
 if timings:write(a.output/'solver_times.csv',timings)
 print(summary)
if __name__=='__main__':main()
