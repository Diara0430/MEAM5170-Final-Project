"""Analyze recorded reference-phase lag and subsequent contact loss, without changing control."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def analyze(joints, digits, original):
    # Approximate phase-clock zero from the sample immediately before phase first advances.
    advancing = next((i for i, row in enumerate(joints)
                      if row['middle_phase_s'] and float(row['middle_phase_s']) > 1e-12), None)
    if advancing is None or advancing == 0:
        raise ValueError('Cannot identify phase start; do not infer a lag')
    start_ms = float(joints[advancing - 1]['ms'])
    result = {'phase_start_estimate_ms': start_ms}
    for requested in (100, 180, 220, 300):
        j = min(joints, key=lambda row: abs(float(row['ms']) - requested))
        d = min(digits, key=lambda row: abs(float(row['ms']) - float(j['ms'])))
        o = min(original, key=lambda row: abs(float(row['ms']) - float(j['ms'])))
        if abs(float(j['ms']) - requested) > 1.1 or abs(float(d['ms']) - float(j['ms'])) > 1.1:
            raise ValueError('Missing aligned 2 ms sample')
        result[f'sample_{requested}_ms'] = round(float(j['ms']), 3)
        for name in ('middle', 'ring'):
            lag = float(j['ms']) - start_ms - 1000 * float(j[name + '_phase_s'])
            result[f'{name}_lag_{requested}_ms'] = round(lag, 3)
            result[f'{name}_q_difference_{requested}_rad'] = round(float(j[name + '_q_rad']) - float(o[name + '_q_rad']), 5)
            result[f'{name}_actuator_target_difference_{requested}_rad'] = round(float(j[name + '_target_rad']) - float(o[name + '_target_rad']), 5)
            # Once both phases exceed the 140 ms reference duration, shape references coincide.
            result[f'{name}_reference_phase_complete_{requested}'] = int(float(j[name + '_phase_s']) >= .14 - 1e-10)
        result[f'loaded_mask_{requested}'] = d['loaded_mask']
        result[f'opposed_{requested}'] = d['stable_opposed']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dirs', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows = []
    for root in args.input_dirs:
        for trial in read(root / 'trials.csv'):
            if trial['policy'] != 'active':
                continue
            folder = root / ('capture_' + trial['capture'])
            row = {key: trial[key] for key in ('seed', 'case', 'profile', 'capture', 'held')}
            row.update(analyze(read(folder / 'active_joints.csv'), read(folder / 'active_digit.csv'), read(folder / 'original_joints.csv')))
            rows.append(row)
    if not rows:
        raise ValueError('No active trials found')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} capture summaries to {args.output}')


if __name__ == '__main__':
    main()
