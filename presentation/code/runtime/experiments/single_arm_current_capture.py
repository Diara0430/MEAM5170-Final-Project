"""Save native frames from the two current single-arm policies for offline video."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import fixed_preshape_tactile_confirmation as fixed
from experiments import mobile_plan_gated_confirmation as mobile
from experiments import mobile_plan_gated_preshape as mobile_core
from experiments.continuous_front_catch import run_observed_sequence
from experiments.mobile_preshape_transfer import confirmation_tape
from experiments.single_arm_paired_validation import PERIODS, fresh_tape


PLATFORMS = ('fixed', 'mobile')
FIXED_SPEED_SCALE = 1.40
SEEDS = {'fixed': 16321, 'mobile': 16351}
CONTROLLERS = {'fixed': 'fixed_fast_preshape_plus_observed_tactile', 'mobile': 'applied_mpc_plan_gated_preshape'}


def recipe(platform):
    seed = SEEDS[platform]
    if platform == 'fixed':
        tape, groups = fresh_tape('fixed', seed, fixed_family='front', front_speed_scale=FIXED_SPEED_SCALE)
    else:
        tape, groups = confirmation_tape(seed)
    if len(tape) != {'fixed': 6, 'mobile': 13}[platform] or len(groups) != len(tape):
        raise ValueError('The video launcher does not match the preselected sequence')
    return seed, tape, groups


class NativeCapture:
    def __init__(self):
        self.frames = []
        self.initial_qpos = None

    def record(self, model, data, launches, **kwargs):
        if self.initial_qpos is not None or abs(data.time) > 1.e-8:
            raise ValueError('The showcase must be a single native rollout from time zero')
        self.initial_qpos = data.qpos.copy()
        self.step = model.opt.timestep
        self.nq = model.nq
        return run_observed_sequence(model, data, launches, capture_frames=self.frames, **kwargs)

    def arrays(self, completed, period):
        if not self.frames or completed == 0:
            raise ValueError('The rollout did not save a full physical shot interval')
        time, shot, poses, palm, plan, forecast, observed, *base = zip(*self.frames)
        time, shot, poses = np.asarray(time), np.asarray(shot), np.asarray(poses)
        if (time.size < 2 or poses.shape != (time.size, self.nq) or abs(time[0]) > 1.e-8
                or abs(time[-1] - completed * period) > 1.e-8
                or not np.allclose(np.diff(time), self.step, rtol=0., atol=1.e-8)
                or set(shot) != set(range(completed))):
            raise ValueError('The captured raw frames skip time or disagree with completed shots')
        arrays = dict(time=time, shot=shot, qpos=poses, prelaunch_qpos=self.initial_qpos,
                      palm=np.asarray(palm), plan=np.asarray(plan), forecast=np.asarray(forecast),
                      observed=np.asarray(observed))
        if base:
            arrays['base_goal'] = np.asarray(base[0])
        return arrays


def capture(platform, output):
    seed, tape, groups = recipe(platform)
    tape_length = len(tape)
    recorder = NativeCapture()
    if platform == 'fixed':
        with patch.object(fixed, 'run_observed_sequence', recorder.record):
            result = fixed.run_policy(seed, tape, enabled=True)
    else:
        with patch.object(mobile_core, 'run_observed_sequence', recorder.record):
            result = mobile.run_policy(seed, tape, 'plan_gated')
    rows = result['rows']
    period = PERIODS[platform]
    arrays = recorder.arrays(len(rows), period)
    duration = float(arrays['time'][-1])
    if rows[-1]['release_s'] >= duration - recorder.step or (len(rows) != tape_length) != bool(result['cadence_failure']):
        raise ValueError('The first or final physical segment is missing from the video capture')
    summary = dict(platform=platform, controller=CONTROLLERS[platform], seed=seed, planned_shots=tape_length,
                   duration_s=duration, period_s=period, physics_step_s=recorder.step, previous_ball=True,
                   held=sum(row['held'] for row in rows), qualified=sum(row['qualified'] for row in rows),
                   actual_shots=len(rows), cadence_failure=result['cadence_failure'], initial_state_sha256=result['initial_state_sha256'],
                   launcher=tape, groups=groups, results=rows)
    if platform == 'fixed':
        summary['fixed_front_speed_scale'] = FIXED_SPEED_SCALE
    trace_path = output.with_name(output.name + '_trace.npz')
    result_path = output.with_name(output.name + '_results.json')
    trace_temp = trace_path.with_suffix('.tmp')
    result_temp = result_path.with_suffix('.tmp')
    with trace_temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    result_temp.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    trace_temp.replace(trace_path)
    result_temp.replace(result_path)
    print(platform, seed, f'{len(rows)}/{tape_length} launched', f"H={summary['held']} Q={summary['qualified']}",
          f'{duration:.3f}s', result['cadence_failure'] or 'complete', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform', choices=PLATFORMS, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Stem for the NPZ and JSON capture files')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.plan_only:
        seed, tape, groups = recipe(args.platform)
        print(args.platform, seed, len(tape), tuple(groups))
        return
    capture(args.platform, args.output)


if __name__ == '__main__':
    main()
