"""Offline observer sensitivity study; no changes to simulated controls.

Run identical catches using greedy or minimum-total-cost maximum-cardinality
associations. Alternative matches are sensitivity checks, not ground truth.
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment
from experiments import material_patch_audit as tracker
from experiments.analyze_material_patch import summarize, read


def optimal_associate(previous, current, radius=.002):
    """Match as many valid pairs as possible, then minimize total distance."""
    n, m = len(current), len(previous)
    if not n or not m:
        return {}
    # Each row has a unique dummy column. A dummy costs more than any possible
    # change in the total cost of all valid pairs, ensuring maximal cardinality.
    penalty = (n + 1) * radius
    costs = np.full((n, m+n), 10 * (n+1) * penalty)
    for j in range(n):
        costs[j, m+j] = penalty
        for i, old in enumerate(previous):
            new = current[j]
            if old['geom'] != new['geom']:
                continue
            do = np.linalg.norm(old['object_local']-new['object_local'])
            dh = np.linalg.norm(old['hand_local']-new['hand_local'])
            if do <= radius and dh <= radius:
                costs[j, i] = max(do, dh)
    rows, cols = linear_sum_assignment(costs)
    return {int(j): int(i) for j, i in zip(rows, cols) if i < m and costs[j, i] < penalty}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--shape', choices=('box', 'rock'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    greedy = tracker.associate
    settings = [('greedy_1mm', greedy, .001), ('greedy_2mm', greedy, .002),
                ('greedy_4mm', greedy, .004), ('optimal_2mm', optimal_associate, .002)]
    summaries = []
    baseline = None
    for label, function, radius in settings:
        root = args.output_dir/label
        def associate(previous, current, radius_override=None):
            return function(previous, current, radius=radius)
        argv = ['material_patch_audit', '--seed', str(args.seed), '--case', str(args.case),
                '--shape', args.shape, '--output-dir', str(root)]
        with patch.object(tracker, 'associate', associate), patch.object(sys, 'argv', argv):
            tracker.main()
        trials = read(root/'trials.csv')
        # Exclude diagnostic patch count when checking that outcomes are unchanged.
        signature = [{k: v for k, v in row.items() if k != 'patch_rows'} for row in trials]
        frame_hashes = [digest(root/f'{args.shape}_{args.case}_{row["policy"]}_frames.csv') for row in trials]
        if baseline is None:
            baseline = signature, frame_hashes
        elif (signature, frame_hashes) != baseline:
            raise AssertionError(f'Simulated outcomes or frame traces changed: {label}')
        for trial in trials:
            rows = read(root/(trial['policy']+'_patches.csv'))
            if len(rows) != int(trial['patch_rows']):
                raise AssertionError('Incomplete patch log')
            for start in (600, 800, 1000, 1200, 1400):
                for group in (-1, 0, 1, 2, 3):
                    result = summarize(rows, start, start+200, group)
                    summaries.append(dict(seed=args.seed, case=args.case, shape=args.shape,
                                          method=label, policy=trial['policy'], held=trial['held'],
                                          start_ms=start, end_ms=start+200, group=group, **result))
        print(label, 'outcomes and frames identical', flush=True)
    with (args.output_dir/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == '__main__':
    main()
