"""Separate the effects of speed-gated preshape and observed tactile closure."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import fixed_preshape_tactile_confirmation as fixed
from experiments.fixed_tactile_fallback_validation import SPEED_SCALES
from experiments.learned_velocity_match import ROOT
from experiments.single_arm_paired_validation import fresh_tape
from experiments.two_cart_early_recovery import write_checkpoint


SEEDS = tuple(range(16081,16097))
MODES = ('original','preshape','tactile','both')
ORDERS = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))


class StockAngleTrace(fixed.PreshapeTouchTrace):
    # Keep the same camera-speed calculation and first-touch telemetry in all cells.
    minimum_speed_m_s = float('inf')


def experiment(seed,tape,mode):
    hand = fixed.PreshapeTouchTrace if mode in ('preshape','both') else StockAngleTrace
    with patch.object(fixed,'PreshapeTouchTrace',hand):
        trial = fixed.run_policy(seed,tape,mode in ('tactile','both'))
    return trial


def counts(rows,scheduled):
    return Counter(scheduled=scheduled, launched=len(rows), forecast=sum(r['forecast_s'] is not None for r in rows),
        planned=sum(r['plan_s'] is not None for r in rows), touched=sum(r['contact_s'] is not None for r in rows),
        held=sum(r['held'] for r in rows), qualified=sum(r['qualified'] for r in rows),
        mpc_qualified=sum(r['active_mpc_qualified'] for r in rows),
        fallback_qualified=sum(r['qualified'] and not r['active_mpc_qualified'] for r in rows),
        observed_fast=sum(r['fast_preshape_observed_speed_m_s'] is not None and
                          r['fast_preshape_observed_speed_m_s']>=fixed.FixedFastPreshape.minimum_speed_m_s for r in rows),
        strong_angle=sum(r['fast_preshape_angle_rad']==fixed.PRESHAPE_RAD for r in rows),
        tactile_triggers=sum(bool(r['tactile_fallback'] and r['tactile_fallback']['applied']) for r in rows))


def summarize(episodes):
    totals = {mode:Counter() for mode in MODES}
    by_scale = {}
    planned = np.asarray([len(ep['launcher']) for ep in episodes])
    cluster = np.random.default_rng(4140).integers(0,len(episodes),(10000,len(episodes)))
    outcomes = {key: {mode:[] for mode in MODES} for key in ('held','qualified','active_mpc_qualified')}
    for ep in episodes:
        scale = str(ep['scale'])
        for mode,trial in ep['trials'].items():
            rows=trial['rows']
            count = counts(rows,len(ep['launcher']))
            totals[mode].update(count)
            by_scale.setdefault(scale,{m:Counter() for m in MODES})[mode].update(count)
            for key,results in outcomes.items():
                values=[int(r[key]) for r in rows]
                results[mode].append(values+[0]*(len(ep['launcher'])-len(values)))
    effects={}
    contrasts = dict(both_vs_original=[-1,0,0,1],preshape_alone=[-1,1,0,0],
                     tactile_alone=[-1,0,1,0],interaction=[1,-1,-1,1])
    for key,cells in outcomes.items():
        vals=np.asarray([cells[m] for m in MODES])
        effects[key]={}
        for name,weights in contrasts.items():
            delta=np.tensordot(weights,vals,axes=1)
            per_seed=delta.sum(axis=1)
            sampled=100*per_seed[cluster].sum(axis=1)/planned[cluster].sum(axis=1)
            out=dict(count=int(per_seed.sum()),percentage_points=float(100*per_seed.sum()/planned.sum()),
                     sequence_bootstrap_95_pp=np.quantile(sampled,[.025,.975]).tolist() if len(episodes)>1 else None)
            if name!='interaction':
                out.update(gains=int(np.sum(delta>0)),losses=int(np.sum(delta<0)))
            effects[key][name]=out
    return dict(totals=totals,by_speed_scale=by_scale,effects=effects)


def validate(path,limit):
    settings=dict(seeds=list(SEEDS),speed_scales=list(SPEED_SCALES),modes=list(MODES),
                  design='four policy cells on every identical continuous tape; four balanced orders per speed scale')
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(settings=settings,episodes=[])
    if report['settings']!=settings:
        raise ValueError('Incompatible factorial checkpoint')
    for idx,seed in enumerate(SEEDS[:limit]):
        scale = SPEED_SCALES[idx % len(SPEED_SCALES)]
        order=[MODES[i] for i in ORDERS[(idx//4+idx%4)%4]]
        if idx==len(report['episodes']):
            tape,groups=fresh_tape('fixed',seed,fixed_family='front',front_speed_scale=scale)
            report['episodes'].append(dict(seed=seed,scale=scale,launcher=tape,groups=groups,order=order,trials={}))
        ep=report['episodes'][idx]
        if ep['seed']!=seed or ep['order']!=order or ep['scale']!=scale:
            raise ValueError('Different experimental order or speed')
        for mode in order:
            if mode in ep['trials']:
                continue
            trial=experiment(seed,ep['launcher'],mode)
            ep['trials'][mode]=trial
            if len({r['initial_state_sha256'] for r in ep['trials'].values()})!=1:
                raise ValueError('Policy cells did not start from identical native states')
            done=[e for e in report['episodes'] if len(e['trials'])==4]
            if done:
                report['summary']=summarize(done)
            report['complete']=len(done)==len(SEEDS)
            write_checkpoint(path,report)
            metrics=counts(trial['rows'],len(ep['launcher']))
            print(seed,mode, metrics['launched'],metrics['held'],metrics['qualified'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--output',type=Path,default=ROOT / 'fixed_grasp_factorial.json')
    args=parser.parse_args()
    if args.limit is not None and not 1<=args.limit<=len(SEEDS):
        parser.error('limit must be 1 through 16')
    validate(args.output,args.limit)
