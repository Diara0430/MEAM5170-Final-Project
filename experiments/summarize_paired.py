"""Paired summary of palm_balance_study / anti_slide_study outputs (exact McNemar test against ``support``)."""
import argparse
import csv
from collections import defaultdict
from math import comb
from pathlib import Path


def mcnemar(gain, loss):
    n = gain + loss
    if n == 0:
        return 1.
    k = min(gain, loss)
    return min(1., 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--baseline", default="support")
    parser.add_argument("--metrics", nargs="+", default=["held", "qualified"])
    parser.add_argument("--pairs", nargs="+", metavar="BASE:METHOD",
                        help="only print compact paired lines for these comparisons")
    args = parser.parse_args()
    rows = [r for path in args.inputs for r in csv.DictReader(path.open())]
    by = defaultdict(dict)
    for r in rows:
        by[(r["shape"], r["seed"], r["scenario"])][r["method"]] = r
    if args.pairs:
        for pair in args.pairs:
            a, b = pair.split(":")
            keys = [k for k in by if a in by[k] and b in by[k]]
            parts = []
            for metric in args.metrics:
                gain = sum(int(by[k][b][metric]) > int(by[k][a][metric]) for k in keys)
                loss = sum(int(by[k][a][metric]) > int(by[k][b][metric]) for k in keys)
                parts.append(f"{metric} {sum(int(by[k][a][metric]) for k in keys)}->"
                             f"{sum(int(by[k][b][metric]) for k in keys)} ({gain}/{loss}, p={mcnemar(gain, loss):.3f})")
            over = [sum(float(by[k][m]["peak_accel"]) > 4 for k in keys) for m in (a, b)]
            line = f"{b:22s} n={len(keys)} " + " | ".join(parts) + f" | accel>4 {over[0]}->{over[1]}"
            if "floor_ms" in rows[0]:
                floor = [sum(by[k][m]["floor_ms"] != "" for k in keys) for m in (a, b)]
                line += f" floor {floor[0]}->{floor[1]}"
            print(line)
        return
    methods = sorted({r["method"] for r in rows} - {args.baseline})
    shapes = sorted({r["shape"] for r in rows})
    print(f"{'method':10s} {'metric':9s} " + " ".join(f"{s:>10s}" for s in shapes) + "      total  gain/loss      p")
    for metric in args.metrics:
        for m in [args.baseline] + methods:
            per, gain, loss, total = [], 0, 0, 0
            for s in shapes:
                keys = [k for k in by if k[0] == s and m in by[k] and args.baseline in by[k]]
                per.append(f"{sum(int(by[k][m][metric]) for k in keys):4d}/{len(keys):<5d}")
                for k in keys:
                    a, b = int(by[k][args.baseline][metric]), int(by[k][m][metric])
                    gain += b > a
                    loss += a > b
                    total += b
            n = sum(1 for k in by if m in by[k] and args.baseline in by[k])
            tail = "" if m == args.baseline else f"  {gain:3d}/{loss:<3d}  {mcnemar(gain, loss):.3f}"
            print(f"{m:10s} {metric:9s} " + " ".join(per) + f"  {total:4d}/{n:<4d}" + tail)
    for m in methods:
        keys = [k for k in by if m in by[k]]
        accel = sum(float(by[k][m]["peak_accel"]) > 4 for k in keys)
        base = sum(float(by[k][args.baseline]["peak_accel"]) > 4 for k in keys)
        accepted = sum(int(by[k][m]["accepted"]) for k in keys)
        line = f"{m}: accel>4 {accel} (support {base}); accepted {accepted}/{len(keys)}"
        if "balance_steps" in by[keys[0]][m]:
            tilt = sorted(float(by[k][m]["balance_max_palm_tilt_deg"] or 0) for k in keys
                          if by[k][m]["balance_steps"] not in ("", "0"))
            line += f"; median applied palm tilt {tilt[len(tilt)//2] if tilt else float('nan'):.1f} deg"
        print(line)


if __name__ == "__main__":
    main()
