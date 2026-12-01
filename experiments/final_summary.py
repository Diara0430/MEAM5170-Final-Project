"""Final evaluation table: fixed configurations on fresh seeds (4001-4012), Wilson 95 % intervals,
exact paired McNemar tests against the baseline of each task.

Ball (60 g, 50 mm), per wind condition, 96 throws each:
  baseline  wind_catch.py: observed_long_arc configuration, ls observer, 0.08 m fallback,
            contact-triggered closure (the archived wind result)
  final     wind_rolling.py: rolling track_reserve_edge pipeline + WindTrack wind estimate +
            best-effort fallback (0.08 m) + contact-triggered closure
Irregular objects (box, cylinder, ellipsoid, rock), 96 throws each:
  baseline  shape_catch ``support`` with contact-triggered closure (grasp "original")
  final     ``support`` with fingers closing 115 ms before predicted arrival (grasp "early_close")
Both tasks under the normal camera (2 mm, 20 ms) and, for the final configurations and the
irregular baseline, the noisy camera (4 mm, 40 ms). No learning is used anywhere.
"""
import argparse
import csv
import glob
from pathlib import Path

from experiments.wind_profiles import mcnemar_exact, wilson

OUTCOMES = ("held", "qualified")


def read(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8-sig") as f:
            rows.extend(csv.DictReader(f))
    return rows


def load(root):
    """Return {(task, condition, camera, method): {(seed, case): row}}."""
    table = {}

    def put(task, condition, camera, method, row, case_key):
        table.setdefault((task, condition, camera, method), {})[(row["seed"], row[case_key])] = row

    for camera in ("normal", "noisy"):
        for row in read(f"{root}/ball_{camera}_*.csv"):
            put("ball", row["wind_profile"], camera, "final", row, "case")
        for row in read(f"{root}/obj_{camera}_*.csv"):
            method = "final" if row["method"].endswith("+lead115") else "baseline"
            put(row["shape"], "-", camera, method, row, "scenario")
    for row in read(f"{root}/ball_old_*/trials.csv"):
        put("ball", row["profile"], "normal", "baseline", row, "case")
    return table


def summarize(table):
    out = []
    for (task, condition, camera, method), rows in sorted(table.items()):
        entry = dict(task=task, condition=condition, camera=camera, method=method, n=len(rows))
        for outcome in OUTCOMES:
            k = sum(int(r[outcome]) for r in rows.values())
            low, high = wilson(k, len(rows))
            entry.update({outcome: k, f"{outcome}_ci_low": round(low, 3), f"{outcome}_ci_high": round(high, 3)})
        base = table.get((task, condition, camera, "baseline"))
        if method == "final" and base is not None:
            keys = sorted(set(rows) & set(base))
            for outcome in OUTCOMES:
                only_final = sum(int(rows[k][outcome]) and not int(base[k][outcome]) for k in keys)
                only_base = sum(int(base[k][outcome]) and not int(rows[k][outcome]) for k in keys)
                entry[f"{outcome}_vs_baseline_p"] = round(mcnemar_exact(only_base, only_final), 4)
            entry["paired_n"] = len(keys)
        out.append(entry)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs/final")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(load(args.runs))
    keys = list(dict.fromkeys(k for r in summary for k in r))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary)
    for r in summary:
        p = "" if "paired_n" not in r else f"  p(held)={r['held_vs_baseline_p']} p(qual)={r['qualified_vs_baseline_p']}"
        print(f"{r['task']:9s} {r['condition']:6s} {r['camera']:6s} {r['method']:8s} n={r['n']:3d} "
              f"held {r['held']:3d} [{r['held_ci_low']:.2f},{r['held_ci_high']:.2f}] "
              f"qualified {r['qualified']:3d} [{r['qualified_ci_low']:.2f},{r['qualified_ci_high']:.2f}]{p}")


if __name__ == "__main__":
    main()
