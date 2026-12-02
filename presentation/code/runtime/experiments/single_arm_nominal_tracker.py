"""Paired live catches with two nominal tracking laws under the same safety filter."""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from controllers.catching_mpc import AccelerationReference
from controllers.deadline_arm_filter import DeadlineArmFilter
from experiments import continuous_front_catch as continuous
from experiments import fixed_heading_ready as ready
from experiments import mobile_plan_gated_confirmation as mobile
from experiments.fixed_heading_generalization import plan
from experiments.fixed_preshape_tactile_confirmation import run_policy as fixed_policy
from experiments.mobile_preshape_transfer import confirmation_tape
from experiments.single_arm_evidence_audit import cluster_interval, rows_pair, scores


RUNS = Path(__file__).resolve().parents[1] / 'runs'
MODES = ('pd_gravity', 'inverse')
SEEDS = {'fixed': {'development': range(17181,17189), 'confirmation': range(17201,17217),
                   'poster_replication': range(22641,22657)},
         'mobile': {'development': range(17191,17199), 'confirmation': range(17241,17257),
                    'poster_replication': range(22601,22617)}}


class InstrumentedTracker(DeadlineArmFilter):
    def __init__(self, *args, selected, **kwargs):
        super().__init__(*args, **kwargs)
        self.selected = selected
        self.active_steps = self.missed_active = 0
        self.square_error = 0.
        self.first_command = None

    def command(self, data, ref, stamp):
        # Only change an actual incoming interception. Initial holding, capture braking,
        # tactile response and outgoing return use the same inverse-dynamics controller.
        active = isinstance(ref, AccelerationReference) and ref.incoming_speed > 0. and not self.touched
        self.mode = self.selected if active else 'inverse'
        super().command(data, ref, stamp)
        if active:
            q_ref,v_ref,a_ref = ref.reference(stamp)
            self.active_steps += 1
            self.missed_active += self.last_missed
            self.square_error += float(np.mean((q_ref-data.qpos[self.qadr])**2))
            if self.first_command is None:
                inputs = np.concatenate((data.qpos, data.qvel, q_ref, v_ref, a_ref))
                self.first_command = dict(time_s=float(stamp),
                    input_sha256=sha256(inputs.tobytes()).hexdigest(), late=bool(self.last_missed),
                    applied_target=data.ctrl[self.ids].tolist())

    def summary(self):
        return dict(steps=self.active_steps, missed=self.missed_active, first=self.first_command,
            tracking_rmse_rad=np.sqrt(self.square_error/self.active_steps) if self.active_steps else None)


def run_tape(platform, seed, tape, mode, setup, guard=None):
    trackers=[]
    def make_tracker(*args, **kwargs):
        tracker=InstrumentedTracker(*args, selected=mode, **kwargs)
        trackers.append(tracker)
        return tracker

    compare=partial(continuous.compare,tracker_type=make_tracker)
    with patch.object(continuous,'compare',compare):
        if platform=='fixed':
            count=len(tape) if guard is None else guard['shot']-1
            if count:
                trial=fixed_policy(seed,tape[:count],True,ready_posture=setup['ready_q_rad']['raised_ready'],
                                   release_reset_type=ready.FixedHeadingReleaseReset)
            else:
                trial=dict(rows=[],cadence_failure=None,initial_state_sha256=None)
            ready.record_unlaunched(trial,tape,guard)
        else:
            trial=mobile.run_policy(seed,tape,'plan_gated')
    if len(trackers)!=len(trial['rows']):
        raise ValueError('Missing a physical shot or its tracking telemetry')
    for row,tracker in zip(trial['rows'],trackers,strict=True):
        event=tracker.summary()
        first=event['first']
        if first is not None and (row['forecast_s'] is None or row['plan_s'] is None or
                first['time_s']+1e-8<max(row['forecast_s'],row['plan_s'])):
            raise ValueError('Nominal interception law activated before forecast and reference delivery')
        row['nominal_tracker']=event
    return trial


def summarize(episodes):
    pairs=[rows_pair(*(ep['trials'][m]['rows'] for m in MODES),len(ep['tape'])) for ep in episodes]
    joint=[pair for block in pairs for pair in block]
    result=scores(joint)
    for outcome in ('held','qualified'):
        def difference(block):
            return 100*sum(int(bool(new and new[outcome]))-int(bool(old and old[outcome])) for old,new in block)
        result[outcome]['sequence_bootstrap_95_pp']=cluster_interval(pairs,difference,len)
    same=Counter()
    for old,new in joint:
        if old and new:
            a,b=(r['nominal_tracker']['first'] for r in (old,new))
            if a and b and a['time_s']==b['time_s'] and a['input_sha256']==b['input_sha256']:
                same['matches']+=1
                if not a['late'] and not b['late']:
                    same['on_time']+=1
                    same['different_applied_command']+=int(np.max(np.abs(np.subtract(
                        a['applied_target'],b['applied_target'])))>1e-8)
    result.update(scheduled=len(joint),matched_first_command=same)
    for j,m in enumerate(MODES):
        rows=[pair[j] for pair in joint if pair[j]]
        active=[r['nominal_tracker'] for r in rows if r['nominal_tracker']['steps']]
        result[m]=dict(launched=len(rows),touched=sum(r['contact_s'] is not None for r in rows),
            exposed=len(active),active_steps=sum(r['steps'] for r in active),late_active=sum(r['missed'] for r in active),
            median_within_shot_tracking_rmse_rad=float(np.median([r['tracking_rmse_rad'] for r in active])) if active else None,
            qp_timeouts=sum(r['qp_overruns'] for r in rows))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform',required=True,choices=SEEDS)
    parser.add_argument('--cohort',default='development',choices=tuple(SEEDS['fixed']))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    platform=args.platform
    seeds=SEEDS[platform][args.cohort]
    path=args.output or RUNS/f'single_arm_nominal_tracker_{platform}_{args.cohort}.json'
    model,setup=ready.calibration() if platform=='fixed' else (None,None)
    settings=dict(platform=platform,seeds=list(seeds),modes=list(MODES),cohort=args.cohort,
        baseline_hand='raised_ready + tactile' if platform=='fixed' else 'plan_gated',
        intervention='Only pre-touch incoming MPC references use the selected nominal tracking law. Both arms of the comparison retain the same acceleration filter, contact preview and 2 ms rejection.',
        primary_score='held and seven-axis qualified per scheduled throw')
    report=ready.read_checkpoint(path) if path.exists() else dict(settings=settings,episodes=[],complete=False)
    if report['settings']!=settings:
        raise ValueError('Configuration mismatch')
    for i,seed in enumerate(seeds):
        if platform=='fixed':
            layout=plan(i,seeds=seeds)
            tape,groups=layout['launcher'],layout['groups']
            _,guard=ready.launcher_prefix(model,setup,tape)
        else:
            tape,groups=confirmation_tape(seed)
            guard=None
        order=MODES if (i+i//4)%2==0 else MODES[::-1]
        if i==len(report['episodes']):
            report['episodes'].append(dict(seed=seed,tape=tape,groups=groups,guard=guard,order=list(order),trials={}))
        ep=report['episodes'][i]
        if ep['seed']!=seed or json.dumps(ep['tape'])!=json.dumps(tape) or ep['order']!=list(order):
            raise ValueError('Unpaired launch schedule')
        for mode in order:
            if mode in ep['trials']:
                continue
            trial=run_tape(platform,seed,tape,mode,setup,guard)
            ep['trials'][mode]=trial
            if len(ep['trials'])==2 and len({item['initial_state_sha256'] for item in ep['trials'].values()})!=1:
                raise ValueError('Different paired initial conditions')
            done=[e for e in report['episodes'] if len(e['trials'])==2]
            report['complete']=len(done)==len(seeds)
            if done:
                report['summary']=summarize(done)
            ready.write_checkpoint(path,report)
            print(platform,seed,mode,sum(r['qualified'] for r in trial['rows']),flush=True)


if __name__=='__main__':
    main()
