"""Checkpointed, paired hold-compliance study; one process per seed."""
import argparse
import csv
from pathlib import Path

from controllers import timing
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.scanned_study import CONFIGS, DEV, ORIGINAL, TEST, run
from scene_setup.scene import build_scene


DEVELOPMENT = tuple(range(1301, 1307))
CONFIRMATION = tuple(range(753001, 753007))
CANDIDATES = ('hold_g50_t150', 'hold_g50_t300', 'hold_g75_t150', 'hold_g75_t300')


def study(seed, phase, output, candidate=None):
    if phase in ('development','references','tactile_fixed'):
        if seed not in DEVELOPMENT: raise ValueError('Not a development seed')
        shapes = DEV + ORIGINAL
        configs = (('realizable', *CANDIDATES) if phase=='development' else
                   ('hold_tactile_reference',) if phase=='tactile_fixed' else
                   ('hold_cap','tactile_reference_base','hold_tactile_reference'))
    else:
        if seed not in CONFIRMATION or candidate not in CANDIDATES:
            raise ValueError('Require a preregistered confirmation seed and selected candidate')
        shapes, configs = TEST + ORIGINAL, ('realizable', candidate)
    timing.set_mode('fixed')
    output.parent.mkdir(parents=True, exist_ok=True)
    seen=set(); header=None
    if output.exists():
        with output.open(newline='', encoding='utf-8') as f:
            reader=csv.DictReader(f);header=reader.fieldnames
            for row in reader:
                key=(row['shape'],int(row['seed']),int(row['scenario']),row['config'])
                if key in seen or key[0] not in shapes or key[1]!=seed or key[3] not in configs:
                    raise ValueError('Incompatible or duplicate checkpoint row')
                seen.add(key)
    with output.open('a', newline='', encoding='utf-8') as f:
        writer=None if header is None else csv.DictWriter(f,fieldnames=header)
        for shape in shapes:
            model=build_scene(shape);center=capture_center(initial(model))
            for case,p,v,*_ in throws(center,model.opt.gravity,seed):
                order=configs if (seed+case)%2 else configs[::-1]
                for config in order:
                    key=(shape,seed,case,config)
                    if key in seen: continue
                    row=run(model,seed,case,p,v,shape,config,per_group=True)
                    if writer is None:
                        header=list(row);writer=csv.DictWriter(f,fieldnames=header);writer.writeheader()
                    if set(row)!=set(header):raise ValueError('Incompatible output schema')
                    writer.writerow(row);f.flush();seen.add(key)
                    print(phase,seed,shape,case,config,'held',row['held'],'qualified',row['qualified'],flush=True)
    print('completed',len(seen),'expected',len(shapes)*8*len(configs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('development','references','tactile_fixed','confirmation'),required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--candidate',choices=CANDIDATES)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();study(a.seed,a.phase,a.output,a.candidate)
