"""Analyze exploratory known-model and tactile-only reference controllers."""
import argparse
from pathlib import Path
from experiments.analyze_hold_compliance import read_rows, summarize, write
from experiments.hold_compliance_study import DEVELOPMENT
from experiments.scanned_study import DEV, ORIGINAL


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--development',type=Path,required=True)
    p.add_argument('--references',type=Path,required=True);p.add_argument('--tactile-fixed',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    shapes=DEV+ORIGINAL
    base=read_rows(a.development,DEVELOPMENT,shapes,
        ('realizable','hold_g50_t150','hold_g50_t300','hold_g75_t150','hold_g75_t300'))
    # Read the reference rows without comparing their distinct tactile settings to
    # one another. Individual comparisons below validate matched first contact.
    import csv
    refs={}
    configs=('hold_cap','tactile_reference_base','hold_tactile_reference')
    for seed in DEVELOPMENT:
        with (a.references/f'seed_{seed}.csv').open(newline='',encoding='utf-8') as f:
            for row in csv.DictReader(f):
                key=(row['shape'],int(row['seed']),int(row['scenario']),row['config'])
                if key in refs:raise ValueError(f'Duplicate reference {key}')
                refs[key]=row
    expected={(s,seed,cfg,case) for s in shapes for seed in DEVELOPMENT for cfg in configs for case in range(8)}
    observed={(s,seed,cfg,case) for s,seed,case,cfg in refs}
    if observed!=expected:raise ValueError(f'Incomplete reference grid {len(observed)}/{len(expected)}')
    fixed={}
    for seed in DEVELOPMENT:
        with (a.tactile_fixed/f'seed_{seed}.csv').open(newline='',encoding='utf-8') as f:
            for row in csv.DictReader(f):
                key=(row['shape'],int(row['seed']),int(row['scenario']),row['config'])
                if key in fixed: raise ValueError(f'Duplicate corrected reference {key}')
                fixed[key]=row
    expected_fixed={(s,seed,case,'hold_tactile_reference') for s in shapes for seed in DEVELOPMENT for case in range(8)}
    if set(fixed)!=expected_fixed: raise ValueError(f'Incomplete corrected grid {len(fixed)}/{len(expected_fixed)}')
    refs.update(fixed)  # Preserve the invalid original files; use corrected rows in memory only.
    cap={};tactile={}
    for shape in shapes:
        for seed in DEVELOPMENT:
            for case in range(8):
                key=(shape,seed,case)
                cap[(*key,'realizable')]=base[(*key,'realizable')]
                cap[(*key,'hold_cap')]=refs[(*key,'hold_cap')]
                tactile[(*key,'realizable')]=refs[(*key,'tactile_reference_base')]
                tactile[(*key,'hold_tactile_reference')]=refs[(*key,'hold_tactile_reference')]
                for pair in (cap,tactile):
                    values=[v for k,v in pair.items() if k[:3]==key]
                    if any(len({r[field] for r in values})!=1 for field in ('accepted','contacted','first_contact_s')):
                        raise ValueError(f'Pre-intervention mismatch {key}')
    groups=(('dev',DEV),('original',ORIGINAL))
    a.output.mkdir(parents=True,exist_ok=False)
    for name,rows,candidate in (('cap',cap,'hold_cap'),('tactile',tactile,'hold_tactile_reference')):
        summary,paired=summarize(rows,groups,DEVELOPMENT,('realizable',candidate))
        # In tactile tables this label refers to upper-bound true-state control,
        # not the realizable policy.
        if name=='tactile':
            for row in summary:
                if row['config']=='realizable':row['config']='tactile_reference_base'
        write(a.output/f'{name}_summary.csv',summary);write(a.output/f'{name}_paired.csv',paired)
        print(name,summary)


if __name__=='__main__':main()
