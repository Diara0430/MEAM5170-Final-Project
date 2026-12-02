"""Record one fresh mobile-arm rollout with tactile hand geometry and softer finger contacts."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import mobile_plan_gated_confirmation as mobile
from experiments import mobile_plan_gated_preshape as core
from experiments.mobile_material_tactile_factorial import launch_tape
from experiments.single_arm_current_capture import NativeCapture
from experiments.single_arm_pad_numeric_live import material_profile, model_sha256
from experiments.tactile_sphere_center import TactileSphereMixin


SEEDS = (18891, 18892, 18893)
WORK = Path(__file__).resolve().parents[2] / 'work'


class VideoHand(TactileSphereMixin, core.PlanGatedPreshape):
    def summary(self):
        return dict(**super().summary(), tactile_geometry=self.decision_summary())


def record(seed):
    tape, groups = launch_tape(seed)
    recorder = NativeCapture()
    materials = {}

    def run(model, data, launches, **kwargs):
        _, profile = material_profile(model, 'finger_k75')
        materials.update(profile)
        try:
            return recorder.record(model, data, launches, **kwargs)
        finally:
            if model_sha256(model) != profile['configured_model_sha256']:
                raise ValueError('Video and controller used different finger material settings')

    with patch.object(core, 'run_observed_sequence', run), patch.object(mobile, 'PlanGatedPreshape', VideoHand):
        result = mobile.run_policy(seed, tape, 'plan_gated')
    rows = result['rows']
    arrays = recorder.arrays(len(rows), core.PERIOD_S)
    assert all('tactile_geometry' in row['preshape_trace'] for row in rows)
    stem = WORK / f'mobile_tactile_material_{seed}'
    summary = dict(seed=seed, platform='mobile', controller='tactile_center_finger_k75',
        planned_shots=len(tape), actual_shots=len(rows), period_s=core.PERIOD_S,
        duration_s=float(arrays['time'][-1]), physics_step_s=recorder.step,
        held=sum(row['held'] for row in rows), qualified=sum(row['qualified'] for row in rows),
        cadence_failure=result['cadence_failure'], initial_state_sha256=result['initial_state_sha256'],
        material=materials, launcher=tape, groups=groups, results=rows)
    np.savez_compressed(stem.with_name(stem.name + '_trace.npz'), **arrays)
    stem.with_name(stem.name + '_results.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return summary


if __name__ == '__main__':
    attempts = []
    for seed in SEEDS:
        result = record(seed)
        attempt = {key:result[key] for key in ('seed','planned_shots','actual_shots','duration_s','cadence_failure','held','qualified')}
        attempts.append(attempt)
        print(attempt, flush=True)
        if result['actual_shots'] == result['planned_shots']:
            break
    manifest = dict(selection='First uninterrupted sequence in the listed seed order, independent of held or qualified count. All attempted seeds recorded.',
                    seed_order=SEEDS, attempts=attempts)
    (WORK/'mobile_tactile_material_video_selection.json').write_text(json.dumps(manifest, indent=2)+'\n',encoding='utf-8')
