"""Paired native vs receding-replanning cart study (results/mobile_replan/PROTOCOL.md).

  python -m experiments.mobile_replan_study --seeds 47001 47002 --output runs/mobile_replan/development
  python -m experiments.mobile_replan_study --summarize runs/mobile_replan/development
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from math import comb

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("calm", "steady", "gust", "strong")
POLICIES = {"native": ("--wind-estimate",), "replan": ("--wind-estimate", "--base-replan")}


def job(seed, profile, policy, out):
    target = out / f"{policy}_{profile}_{seed}.json"
    if target.exists():
        return target
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", MEAM_TIMING="fixed")
    log = out / f"{policy}_{profile}_{seed}.log"
    with log.open("w") as f:
        subprocess.run([sys.executable, "-B", str(ROOT / "presentation/code/run.py"), "--repo-root", str(ROOT),
                        "mobile", "--seed", str(seed), "--shots", "3", "--timing", "fixed",
                        "--wind-profile", profile, *POLICIES[policy], "--output", str(target)],
                       cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    return target


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.
    k = min(wins, losses)
    return min(1., 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def mcnemar(b, c):
    return sign_test(b, c)


def summarize(out):
    rows = {}
    for path in out.glob("*.json"):
        policy, profile, seed = path.stem.split("_")
        data = json.loads(path.read_text(encoding="utf-8"))
        slots = [dict(held=int(bool(r.get("held"))), qualified=int(bool(r.get("qualified")))) for r in data["rows"]]
        slots += [dict(held=0, qualified=0)] * (3 - len(slots))
        rows[policy, profile, seed] = dict(score=data["score"], slots=slots)
    keys = sorted({(p, s) for _, p, s in rows})
    lines = ["| Wind | Native held | Replan held | Native qualified | Replan qualified | qualified native-only / replan-only | McNemar p |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    totals = dict(nh=0, rh=0, nq=0, rq=0)
    better = worse = 0
    for profile in PROFILES:
        nh = rh = nq = rq = b = c = 0
        n = 0
        for p, seed in keys:
            if p != profile or ("native", p, seed) not in rows or ("replan", p, seed) not in rows:
                continue
            a, r = rows["native", p, seed], rows["replan", p, seed]
            n += 3
            nh += a["score"]["held"]; rh += r["score"]["held"]
            nq += a["score"]["qualified"]; rq += r["score"]["qualified"]
            for x, y in zip(a["slots"], r["slots"]):
                b += x["qualified"] and not y["qualified"]
                c += y["qualified"] and not x["qualified"]
            d = r["score"]["qualified"] - a["score"]["qualified"]
            better += d > 0; worse += d < 0
        if n:
            lines.append(f"| {profile} | {nh}/{n} | {rh}/{n} | {nq}/{n} | {rq}/{n} | {b} / {c} | {mcnemar(b, c):.4f} |")
            for k, v in zip(("nh", "rh", "nq", "rq"), (nh, rh, nq, rq)):
                totals[k] += v
    lines.append(f"| **all** | {totals['nh']} | {totals['rh']} | {totals['nq']} | {totals['rq']} | | |")
    lines.append("")
    lines.append(f"Per-sequence qualified: replan better in {better}, worse in {worse}; "
                 f"exact sign test p = {sign_test(better, worse):.4f}.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.summarize:
        print(summarize(args.summarize))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(s, p, q) for s in args.seeds for p in PROFILES for q in POLICIES]
    with ThreadPoolExecutor(args.workers) as pool:
        for path in pool.map(lambda j: job(*j, args.output), jobs):
            print("done", path.name, flush=True)
    print(summarize(args.output))


if __name__ == "__main__":
    main()
