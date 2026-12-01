"""Kinematic ground-truth checks of the production material contact tracker.

The prescribed sphere motion is not a dynamically integrated catch.  It isolates
tracker behavior while MuJoCo computes contact geometry, loads and Jacobians.
"""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from experiments.material_patch_audit import MaterialAudit

XML = '''<mujoco><option timestep="0.002" gravity="0 0 -9.81"/>
<worldbody><geom name="pad" type="plane" size="1 1 .1"/>
<body name="projectile" pos="0 0 .0249"><freejoint/>
<geom name="ball" type="sphere" size=".025" mass=".06" friction="1 .005 .0001"/>
</body></worldbody></mujoco>'''


class BenchmarkAudit(MaterialAudit):
    def __init__(self, model):
        # The production observer expects a LEAP hand; map its palm to a plane.
        self.mapping = SimpleNamespace(projectile=model.geom('ball').id,
                                       group={model.geom('pad').id: -1})
        self.object_body = model.body('projectile').id
        self.rows, self.records, self.previous = [], [], []
        self.next_id = 0


def run(mode):
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    audit = BenchmarkAudit(model)
    speed, radius, dt = .02, .025, .002
    # Reappearance has the same prescribed velocity as before the gap.
    for step in range(201):
        t = step * dt
        gap = mode == 'gap' and 80 <= step < 90
        x = speed*t
        angle = x/radius if mode in ('rolling', 'gap') else 0.
        data.qpos[:] = [x, 0., .030 if gap else .0249,
                        np.cos(angle/2), 0., np.sin(angle/2), 0.]
        data.qvel[:] = [speed, 0., 0., 0., speed/radius if mode in ('rolling', 'gap') else 0., 0.]
        mujoco.mj_forward(model, data)
        audit.observe(model, data, .4+t, 0., None, data.qvel.copy(), None)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in ('rolling', 'sliding', 'gap'):
        audit = run(mode)
        for record in audit.records:
            rows.append({'mode': mode, **record})
        loaded = [r for r in audit.rows if r['palm_contacts']]
        speeds = [r['palm_tangent_weighted_m_s'] for r in loaded]
        patches = sorted({r['patch_id'] for r in audit.records})
        print(f'{mode}: loaded={len(loaded)}, patches={patches}, '
              f'final_anchor_mm={audit.records[-1]["anchor_tangent_mm"]:.4f}, '
              f'median_tangent_speed_m_s={np.median(speeds):.6f}')
        if mode == 'rolling':
            assert len(loaded) == 201 and len(patches) == 1
            assert np.median(speeds) < .0001
            assert audit.records[-1]['anchor_tangent_mm'] < .2
        elif mode == 'sliding':
            assert len(loaded) == 201 and len(patches) == 1
            assert abs(np.median(speeds)-.02) < 1e-8
            assert abs(audit.records[-1]['anchor_tangent_mm']-8.) < 1e-6
        else:
            assert len(loaded) == 191 and len(patches) == 2
            restarted = [r for r in audit.records if r['patch_id'] == patches[1]][0]
            assert restarted['age_steps'] == 1 and restarted['matched'] == 0
            assert restarted['anchor_tangent_mm'] < 1e-9
    with (args.output_dir/'samples.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
