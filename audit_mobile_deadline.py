"""Audit measured base motion at the estimated 150 ms pre-crossing deadline."""
import csv
import json
from math import hypot
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'runs/mobile_integration'
rows=[]
for f in sorted((ROOT/'deadline').glob('*_all.json')):
    result=json.loads(f.read_text(encoding='utf-8'))
    baseline=json.loads((ROOT/'locked'/f.name).read_text(encoding='utf-8'))
    if result['score'] != baseline['score']:
        raise AssertionError(f'Diagnostic rerun changed the fixed-timing score: {f.name}')
    for row in result['rows']:
        requests=row['base_requests']
        crossing = next((r for r in requests if r['time_s'] >= r['crossing_s']-.15-1e-9),None)
        goals=[r for r in requests if r['planned_stop_s'] is not None]
        late=sum(r['planned_stop_s'] > r['crossing_s']-.15+1e-9 for r in goals)
        goal=None if crossing is None else crossing['commanded_goal']
        goal_error=(None if goal is None else hypot(goal[0]-crossing['cart_position'][0],
                                                    goal[1]-crossing['cart_position'][1]))
        rows.append(dict(seed=result['seed'],shot=row['shot'],available=int(crossing is not None),
            deadline_s=None if crossing is None else crossing['crossing_s']-.15,
            sampled_s=None if crossing is None else crossing['time_s'],
            cart_speed_m_s=None if crossing is None else crossing['cart_speed_m_s'],
            goal_error_m=goal_error,
            speed_below_0p02=None if crossing is None else int(crossing['cart_speed_m_s'] <= .02),
            within_1cm_of_goal=None if goal_error is None else int(goal_error <= .01),
            estimates_with_planned_stop=len(goals), estimates_with_late_planned_stop=late))
output=ROOT/'deadline'/'deadline_audit.csv'
with output.open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
available=[r for r in rows if r['available']]
print('shots',len(rows),'deadline samples',len(available),'speed <= 0.02 m/s',
      sum(r['speed_below_0p02'] for r in available), 'within 1 cm of commanded goal',
      sum(r['within_1cm_of_goal'] or 0 for r in available),
      'shots with any planned stop after a revised predicted deadline',
      sum(r['estimates_with_late_planned_stop']>0 for r in rows))
