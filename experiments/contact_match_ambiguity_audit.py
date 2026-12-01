"""Measure possible contact-association ambiguity during existing catch trials.

This instruments the existing tracker without changing its matching or control.
Multiple candidate edges demonstrate ambiguity, not a proven identity switch.
"""
import argparse
import csv
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from experiments import material_patch_audit as tracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--shape', choices=('box', 'rock'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    context = {}
    orig_init = tracker.MaterialAudit.__init__
    orig_observe = tracker.MaterialAudit.observe
    original = tracker.associate
    count = 0

    def instrument_init(self, model):
        nonlocal count
        orig_init(self, model)
        self.audit_policy = ('shadow', 'active', 'shadow_repeat')[count]
        count += 1

    def instrument_observe(self, model, data, t, onset, close, velocity, reference):
        context.update(policy=self.audit_policy, ms=round(1000*(t-onset), 5))
        return orig_observe(self, model, data, t, onset, close, velocity, reference)

    def instrument_associate(previous, current, radius=tracker.MATCH_RADIUS_M):
        edges = []
        for i, old in enumerate(previous):
            for j, new in enumerate(current):
                if old['geom'] != new['geom']:
                    continue
                do = np.linalg.norm(old['object_local']-new['object_local'])
                dh = np.linalg.norm(old['hand_local']-new['hand_local'])
                if do <= radius and dh <= radius:
                    edges.append((i, j, max(do, dh)))
        matches = original(previous, current, radius)
        new_degrees = [sum(j == b for _, b, _ in edges) for j in range(len(current))]
        old_degrees = [sum(i == a for a, _, _ in edges) for i in range(len(previous))]
        ties = []
        for j, degree in enumerate(new_degrees):
            if degree > 1:
                costs = sorted(c for _, b, c in edges if b == j)
                ties.append(1000*(costs[1]-costs[0]))
        records.append(dict(**context, previous=len(previous), current=len(current),
                            candidate_edges=len(edges), matches=len(matches),
                            ambiguous_current=sum(d > 1 for d in new_degrees),
                            ambiguous_previous=sum(d > 1 for d in old_degrees),
                            closest_cost_gap_mm=min(ties) if ties else ''))
        return matches

    argv = ['material_patch_audit', '--seed', str(args.seed), '--case', str(args.case),
            '--shape', args.shape, '--output-dir', str(args.output_dir)]
    with patch.object(tracker.MaterialAudit, '__init__', instrument_init), \
         patch.object(tracker.MaterialAudit, 'observe', instrument_observe), \
         patch.object(tracker, 'associate', instrument_associate), patch.object(sys, 'argv', argv):
        tracker.main()
    with (args.output_dir/'ambiguity.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for policy in ('shadow', 'active', 'shadow_repeat'):
        rows = [r for r in records if r['policy'] == policy]
        ambiguous = sum(r['ambiguous_current']>0 or r['ambiguous_previous']>0 for r in rows)
        print(f'{policy}: {ambiguous}/{len(rows)} steps with competing candidates', flush=True)


if __name__ == '__main__':
    main()
