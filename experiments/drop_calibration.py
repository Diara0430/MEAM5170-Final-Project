"""Drop-test table for calibrating the object-hand contact softness against hardware.

A 60 g object (box 40 x 30 x 20 mm, landing flat, or a 25 mm-radius sphere) is dropped onto a
fixed rigid block whose contact uses ``solref = (timeconst, dampratio)``, at the scene's 2 ms
step and at 0.5 ms, with the object's
``solmix`` near zero so the block's value is used exactly, as in ``set_hand_padding``. For each
impact speed the table gives the peak penetration, contact duration, peak normal force and the
rebound coefficient (upward / downward speed). The same drop on the real palm or fingertip,
filmed at >= 240 fps or measured with a force plate, picks the matching row.
"""
import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np

XML = """
<mujoco>
  <option timestep="{dt}" integrator="implicitfast"/>
  <worldbody>
    <geom name="pad" type="box" size=".1 .1 .02" pos="0 0 -.02" solref="{tc} {dr}"/>
    <body name="object" pos="0 0 .2">
      <freejoint/>
      <geom name="object" {shape} mass=".06" solmix="1e-6" friction=".8 .005 .0001"/>
    </body>
  </worldbody>
</mujoco>
"""
SHAPES = {"box": 'type="box" size=".02 .015 .01"', "sphere": 'type="sphere" size=".025"'}


def drop(timeconst, dampratio, speed, shape="box", duration=.3, timestep=.002):
    model = mujoco.MjModel.from_xml_string(XML.format(tc=timeconst, dr=dampratio, shape=SHAPES[shape], dt=timestep))
    data = mujoco.MjData(model)
    half = model.geom_size[model.geom("object").id][2 if shape == "box" else 0]
    data.qpos[2] = half + .002                       # 2 mm above the pad
    data.qvel[2] = -speed
    mujoco.mj_forward(model, data)
    wrench = np.empty(6)
    depth = force = 0.
    start = end = rebound = None
    for _ in range(int(duration / model.opt.timestep)):
        mujoco.mj_step(model, data)
        total = 0.
        for i, c in enumerate(data.contact):
            if c.efc_address >= 0:
                mujoco.mj_contactForce(model, data, i, wrench)
                total += max(0., wrench[0])
                depth = max(depth, -c.dist)
        if total > 0 and start is None:
            start = data.time
        if start is not None and end is None:
            force = max(force, total)
            if total == 0 and data.qvel[2] > 0:
                end, rebound = data.time, data.qvel[2]
    return dict(shape=shape, timestep_ms=1000*timestep, timeconst_s=timeconst, dampratio=dampratio, impact_speed_m_s=speed,
                peak_penetration_mm=1000*depth, contact_ms=None if end is None else 1000*(end-start),
                peak_force_N=force, rebound_ratio=0. if rebound is None else rebound/speed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [drop(tc, dr, v, shape) for shape in SHAPES for tc in (.004, .008, .01, .02, .04)
            for dr in (1., .3) for v in (1., 2., 3., 4.)]
    # The same stiff contacts at a 0.5 ms step, where a 3-4 m/s impact is resolved over several steps.
    rows += [drop(tc, dr, v, shape, timestep=.0005) for shape in SHAPES for tc in (.001, .002, .004)
             for dr in (1., .3) for v in (1., 2., 3., 4.)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["shape"] == "box" and r["impact_speed_m_s"] == 3. and r["dampratio"] == 1.:
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
