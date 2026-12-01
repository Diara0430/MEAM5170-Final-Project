"""When do contacted-but-not-held catches fail? (diagnostic, controller unchanged)

Reruns ``support`` failures from ``results/irregular_catch/trials_fixed.csv`` in fixed timing
and records, relative to first hand contact, the first time each held-criterion clause breaks:
a raw finger-contact gap after 300 ms, maximum object-palm drift above 25 mm, and floor contact.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from controllers import timing
from experiments import shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene


def failure_events(frames, hold_start=.3, drift_limit=25.):
    """frames: (ms after contact, finger contact, floor, running max drift in mm)."""
    out = dict(first_gap_ms=None, drift_exceed_ms=None, floor_ms=None)
    for ms, finger, floor, drift in frames:
        if out["first_gap_ms"] is None and ms >= 1000*hold_start and not finger:
            out["first_gap_ms"] = ms
        if out["drift_exceed_ms"] is None and drift > drift_limit:
            out["drift_exceed_ms"] = ms
        if out["floor_ms"] is None and floor:
            out["floor_ms"] = ms
    times = [v for v in out.values() if v is not None]
    out["first_failure_ms"] = min(times) if times else None
    return out


def escape_events(local, gap_ms=20.):
    """local: (ms after contact, object centre in palm frame [m], any hand contact).

    ``loss_ms`` is the last step with any non-floor contact; contact never returns afterwards
    (``None`` if contact was never lost for longer than ``gap_ms`` before the end).
    The palm frame's z axis points into the palm, so ``loss_height_mm`` = -z is the
    centre's height above the palm body origin and ``loss_lateral_mm`` its in-plane offset.
    """
    touches = [i for i, (_, _, touch) in enumerate(local) if touch]
    out = dict(loss_ms=None, loss_height_mm=None, loss_lateral_mm=None, contact_height_mm=None,
               contact_lateral_mm=None)
    if not local:
        return out
    rel0 = 1000*local[0][1]
    out.update(contact_height_mm=float(-rel0[2]), contact_lateral_mm=float((rel0[:2] @ rel0[:2])**.5))
    if not touches:
        return out
    last = touches[-1]
    if local[-1][0]-local[last][0] > gap_ms:
        rel = 1000*local[last][1]
        out.update(loss_ms=local[last][0], loss_height_mm=float(-rel[2]),
                   loss_lateral_mm=float((rel[:2] @ rel[:2])**.5))
    return out


def retained_at_end(local, floor_ms, window=20, radius_mm=150.):
    """Object still in the hand when recording ends: no floor contact, hand contact within the
    last ``window`` samples, and centre within ``radius_mm`` of the palm body origin."""
    if not local:
        return dict(retained_end=0, end_ms=None, end_distance_mm=None)
    distance = 1000*float((local[-1][1] @ local[-1][1])**.5)
    touching = any(touch for _, _, touch in local[-window:])
    return dict(retained_end=int(floor_ms is None and touching and distance < radius_mm),
                end_ms=round(local[-1][0]), end_distance_mm=round(distance, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", required=True, choices=("box", "cylinder", "ellipsoid", "rock"))
    parser.add_argument("--source", type=Path, default=Path("results/irregular_catch/trials_fixed.csv"))
    parser.add_argument("--method", default="support")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    timing.set_mode("fixed")
    wanted = [r for r in csv.DictReader(args.source.open())
              if r["method"] == args.method and r["shape"] == args.shape
              and r["contacted"] == "1" and r["held"] == "0"]
    model = build_scene(args.shape)
    projectile, floor = model.geom("projectile").id, model.geom("floor").id
    center = capture_center(initial(model))
    rows = []
    for seed in sorted({int(r["seed"]) for r in wanted}):
        cases = {int(r["scenario"]): r for r in wanted if int(r["seed"]) == seed}
        for case, p, v, *_ in throws(center, model.opt.gravity, seed):
            if case not in cases:
                continue
            frames, local = [], []

            def record(m, d, info, *_):
                if info["first_contact_s"] is None:
                    return
                ms = 1000*(float(d.time)-info["first_contact_s"])
                frames.append((ms, info["finger_contact"], info["floor"], info["drift_mm"]))
                palm = d.body("hand/palm_lower")
                rel = palm.xmat.reshape(3, 3).T @ (d.body("projectile").xpos-palm.xpos)
                touch = any(projectile in (c.geom1, c.geom2) and floor not in (c.geom1, c.geom2)
                            for c in d.contact)
                local.append((ms, rel, touch))
            row = shape_catch.simulate(model, seed, case, p, v, "normal", args.method,
                                       shape=args.shape, spins=(2., 5., 10.), record_frame=record)
            prior = cases[case]
            escape = escape_events(local)
            events = failure_events(frames)
            trace_dir = args.output.parent / "traces"
            trace_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(trace_dir / f"{args.shape}_{seed}_{case}.npz",
                                ms=np.array([x[0] for x in local]), rel=np.array([x[1] for x in local]),
                                touch=np.array([x[2] for x in local]))
            rows.append(dict(seed=seed, case=case, shape=args.shape, held=row["held"],
                             reproduced=int(row["held"] == int(prior["held"])
                                            and abs(row["drift_mm"]-float(prior["drift_mm"])) < 1e-6),
                             drift_mm=row["drift_mm"], hold_rotation_deg=row["hold_rotation_deg"],
                             spin_rad_s=row["spin_rad_s"], **events, **escape,
                             **retained_at_end(local, events["floor_ms"])))
            print(rows[-1], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
