"""Audit an optimistic lower bound on cart braking under revised deadlines."""
import argparse,csv,json
from pathlib import Path
from math import hypot


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[]
 for path in sorted(a.input.glob('*_all.json')):
  result=json.loads(path.read_text(encoding='utf-8'))
  for trial in result['rows']:
   requests=trial['base_requests']
   late=[r for r in requests if r.get('planned_stop_s') is not None and r['planned_stop_s']>r['crossing_s']-.15+1.e-9]
   infeasible=[]
   for r in requests:
    remain=r['crossing_s']-.15-r['time_s']
    lower=max(0.,r['cart_speed_m_s']-.02)/6.2
    if r.get('planned_stop_s') is not None and 0<=remain and lower>remain: infeasible.append(r)
   first=late[0] if late else None
   if first:
    remaining=first['crossing_s']-.15-first['time_s'];speed=first['cart_speed_m_s'];minimum=max(0.,speed-.02)/6.2
    goal=first['commanded_goal'];error=None if goal is None else hypot(*(x-y for x,y in zip(goal,first['cart_position'])))
   else:remaining=speed=minimum=error=None
   rows.append(dict(seed=result['seed'],shot=trial['shot'],late_plan=int(first is not None),
      first_late_time_s=None if first is None else first['time_s'],remaining_to_deadline_s=remaining,
      cart_speed_m_s=speed,goal_error_m=error,ideal_min_brake_s=minimum,
      already_past=int(first is not None and remaining<0),
      any_predeadline_infeasible=int(bool(infeasible)),
      infeasible_samples=len(infeasible),
      optimistic_braking_infeasible=int(first is not None and remaining>=0 and minimum>remaining)))
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('x',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('slots',len(rows),'late',sum(r['late_plan'] for r in rows),'past',sum(r['already_past'] for r in rows),'first optimistic infeasible',sum(r['optimistic_braking_infeasible'] for r in rows),'any',sum(r['any_predeadline_infeasible'] for r in rows))
if __name__=='__main__':main()
