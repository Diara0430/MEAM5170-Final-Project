"""Exercise the production contact tracker on prescribed box/plane poses.

Corner labels are independent geometric reference labels, not solver IDs.
This is a kinematic correspondence test, not a dynamic grasp simulation.
"""
import csv
from pathlib import Path
from types import SimpleNamespace
import argparse

import mujoco
import numpy as np
from experiments.material_patch_audit import MaterialAudit, associate

XML = '''<mujoco><option timestep=".002" gravity="0 0 -9.81"/>
<worldbody><geom name="pad" type="plane" size="1 1 .1"/>
<body name="projectile" pos="0 0 .0099"><freejoint/>
<geom name="box" type="box" size=".020 .015 .010" mass=".06"/>
</body></worldbody></mujoco>'''
CORNERS = np.array([[x, y, z] for x in (-.02, .02)
                    for y in (-.015, .015) for z in (-.01, .01)])


class BoxAudit(MaterialAudit):
    def __init__(self, model):
        self.mapping = SimpleNamespace(projectile=model.geom('box').id,
                                       group={model.geom('pad').id: -1})
        self.object_body = model.body('projectile').id
        self.rows, self.records, self.previous = [], [], []
        self.next_id = 0


def run(mode):
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    audit = BoxAudit(model)
    samples, prior = [], {}
    for step in range(201):
        t = .002 * step
        theta = 0. if mode == 'flat' else .12*np.sin(2*np.pi*t/.4)
        # Maintain a small geometric penetration at the lowest vertex.
        z = .01*np.cos(theta)+.02*abs(np.sin(theta))-.0001
        data.qpos[:] = [.005*t, 0, z, np.cos(theta/2), 0, np.sin(theta/2), 0]
        # Prescribed poses isolate correspondence; they are not an integrated motion.
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        audit.observe(model, data, .4+t, 0., None, data.qvel.copy(), None)
        next_prior = {}
        for point in audit.previous:
            distances = np.linalg.norm(CORNERS-point['object_local'], axis=1)
            corner = int(np.argmin(distances))
            patch = point['patch_id']
            # Closest-vertex labels are meaningful only close to a corner.
            valid = bool(distances[corner] < .001)
            switched = bool(patch in prior and valid and prior[patch] != corner)
            if valid: next_prior[patch] = corner
            samples.append(dict(mode=mode, step=step, time_s=t, patch_id=patch,
                                corner=corner, corner_distance_mm=1000*distances[corner],
                                corner_valid=int(valid), matched=int(point['age']>1),
                                corner_switch=int(switched), age_steps=point['age']))
        prior = next_prior
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for mode in ('flat', 'tilt'):
        rows = run(mode)
        counts = [sum(r['step']==s for r in rows) for s in range(201)]
        tracks = len({r['patch_id'] for r in rows})
        switches = sum(r['corner_switch'] for r in rows)
        valid = sum(r['corner_valid'] for r in rows)
        print(f'{mode}: counts={sorted(set(counts))}, tracks={tracks}, '
              f'valid_corner_labels={valid}/{len(rows)}, corner_switches={switches}')
        assert len(rows)>0 and min(counts)>0
        assert valid == len(rows), 'Corner labels need inspection'
        if mode == 'flat':
            assert set(counts)=={4} and tracks==4 and switches==0
        else:
            assert len(set(counts))>1, 'Expected changing manifold size'
        all_rows.extend(rows)
    # Deliberately ambiguous hypothetical points: labels describe the supplied
    # underlying identity, not information available to the matching algorithm.
    def point(x):
        p = np.array([x, 0., 0.])
        return dict(geom=1, object_local=p, hand_local=p.copy())
    previous = [point(0.), point(.0015)]
    current = [point(.0009), point(.0006)]  # true labels A, B
    matches = associate(previous, current)
    wrong = sum(matches.get(i) != i for i in range(2))
    print(f'ambiguous crossing: matches={matches}, disagreements_with_supplied_labels={wrong}/2')
    assert wrong == 2
    with (args.output_dir/'samples.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        w.writeheader()
        w.writerows(all_rows)


if __name__ == '__main__':
    main()
