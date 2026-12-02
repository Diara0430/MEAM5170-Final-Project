"""Recount the curated simulator evidence with the Python standard library."""

import csv
import json
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONTACT = ("blind_d20", "pred_blind_d20")
TRACKING = ("pd_full20", "id_full20", "id_k75")
TALLIES = ("launched", "touched", "held", "qualified")


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def count(rows, fields):
    return {key: sum(int(row[key]) for row in rows) for key in fields}


def validate_cells(rows, keys, modes):
    for identity, block in groups(rows, keys).items():
        if sorted(row["policy"] for row in block) != sorted(modes):
            raise ValueError(f"Unpaired policies at {identity}")


def validate_limits(row):
    held = int(row["held"])
    if "launched" in row and not int(row["launched"]):
        if int(row["touched"]) or held or int(row["qualified"]) or row["vmax_rad_s"]:
            raise ValueError("Unlaunched slot has physical scores")
        return
    within = (float(row["vmax_rad_s"]) <= 1 and float(row["amax_rad_s2"]) <= 4
              and float(row["joint_margin_rad"]) >= 0 and float(row["max_torque_ratio"]) <= 1.000001)
    if int(held and within) != int(row["qualified"]) or held > int(row["touched"]):
        raise ValueError("Seven-joint result disagrees with the recorded limits")


def fixed_contact():
    rows = read("fixed_contact.csv")
    validate_cells(rows, ("seed", "case", "object", "wind"), CONTACT)
    for row in rows:
        validate_limits(row)
        held = (int(row["accepted"]) and int(row["touched"]) and not int(row["floor"])
                and int(row["hold_steps"]) > 0 and row["hold_steps"] == row["finger_steps"]
                and float(row["drift_mm"]) <= 25)
        if int(held) != int(row["held"]):
            raise ValueError("Stable-hold flag disagrees with the fixed-arm scoring window")
        row["condition"] = row["wind"] if row["object"] == "ball" else "rotating_objects"
    def by_policy(block):
        return {pol: {"throws": len(b), **count(b, ("held", "qualified"))}
                for (pol,), b in groups(block, ("policy",)).items()}
    return {"all": by_policy(rows),
            "by_condition": {k: by_policy(b) for (k,), b in groups(rows, ("condition",)).items()},
            "by_cohort": {k: by_policy(b) for (k,), b in groups(rows, ("cohort",)).items()}}


def mobile():
    rows = read("cart_slots.csv")
    by_study = groups(rows, ("study",))
    output = {}
    for name, modes in (("tracking_material", TRACKING), ("base_motion", ("locked", "movable"))):
        block = by_study[name,]
        validate_cells(block, ("seed", "slot"), modes)
        for row in block:
            validate_limits(row)
        cells = groups(block, ("seed", "slot"))
        aligned = [{row["policy"]: row for row in x} for x in cells.values()]
        scheduled = len(cells)
        def totals(pairs):
            return {m: count([pair[m] for pair in pairs], TALLIES) for m in modes}
        result = {"scheduled_per_policy": scheduled, "totals": totals(aligned)}
        common = [pair for pair in aligned if all(int(pair[m]["launched"]) for m in modes)]
        result.update(common_launches=len(common), common_totals=totals(common))
        if name == "tracking_material":
            contrasts = {}
            for a, b in ((modes[0], modes[1]), (modes[1], modes[2]), (modes[0], modes[2])):
                qdiff = [int(pair[b]["qualified"]) - int(pair[a]["qualified"]) for pair in aligned]
                contrasts[f"{b}_minus_{a}"] = {"gained": qdiff.count(1), "lost": qdiff.count(-1),
                                               "delta_pp": round(100 * sum(qdiff) / scheduled, 3)}
            result["qualified_paired_contrasts"] = contrasts
        else:
            far = [pair for pair in aligned if .35 <= float(pair[modes[0]]["offset_m"]) < .85]
            result.update(far_slots=len(far), far_totals=totals(far))
        output[name] = result
    return output


def controls():
    output = {}
    for (study, platform), rows in groups(read("control_sequences.csv"), ("study", "platform")).items():
        modes = {row["policy"] for row in rows}
        validate_cells(rows, ("seed",), modes)
        for row in rows:
            nums = [int(row[k]) for k in ("scheduled", *TALLIES)]
            if nums != sorted(nums, reverse=True):
                raise ValueError("Sequence outcomes violate their denominators")
        cells = {m: count(block, ("scheduled", *TALLIES)) for (m,), block in groups(rows, ("policy",)).items()}
        result = {"sequences": len({r["seed"] for r in rows}), "totals": cells}
        if study == "torque_velocity":
            q = {key: value["qualified"] for key, value in cells.items()}
            n = cells["inverse"]["scheduled"]
            difference = q["inverse"] - q["inverse_no_velocity"] + q["bias_velocity"] - q["pd_gravity"]
            result["velocity_main_effect_pp"] = round(50 * difference / n, 3)
        output[f"{platform}_{study}"] = result
    return output


def dual():
    rows = read("dual_cart_slots.csv")
    for identity, both in groups(rows, ("seed", "slot")).items():
        if {row["vision"] for row in both} != {"clean", "noisy"} or len(both) != 2:
            raise ValueError(f"Missing paired camera condition for {identity}")
        if any(both[0][key] != both[1][key] for key in ("scene", "burst_size", "bearing", "span", "height", "sequence_s")):
            raise ValueError(f"Dual-cart scenarios differ for {identity}")
    result = {}
    for (profile,), block in groups(rows, ("vision",)).items():
        tapes = groups(block, ("seed",))
        if any(len({r["sequence_s"] for r in tape}) != 1 for tape in tapes.values()):
            raise ValueError("Inconsistent simulated sequence duration")
        duration = sum(float(tape[0]["sequence_s"]) for tape in tapes.values())
        counts = count(block, ("assigned", "touched", "held", "qualified"))
        result[profile] = {"sequences": len(tapes), "throws": len(block), **counts,
                           "seconds": round(duration, 6), "qualified_per_minute": round(60 * counts["qualified"] / duration, 3)}
    return result


def recount():
    return {"fixed_contact": fixed_contact(), "cart_slots": mobile(), "control_sequences": controls(),
            "dual_cart": dual()}


if __name__ == "__main__":
    actual = recount()
    expected = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    if actual != expected:
        raise SystemExit("Evidence does not reproduce summary.json")
    print("Verified all four CSVs, including stable holds, seven-joint qualification and paired catch counts.")
