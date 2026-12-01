"""Report figures, rebuilt only from archived CSVs in ``results/`` (no simulation).

  fig1_final_results      fully qualified rate on the final seeds: baseline, final configuration
                          with simulator truth after contact (upper bound), and the realizable
                          configuration (predictive contact, 20 ms contact detection, no tactile
                          forces); Wilson 95 % intervals
  fig2_lead_sweep         held rate against the finger-closure lead (stiffer 0.01 s hand
                          contact, development seeds), with the 115 ms default
  fig3_wind_stages        ball qualified rate per wind condition through the pipeline changes
                          (fresh seeds 962-973)
  fig4_contact_ablation   qualified rate under contact-sensing variants (final seeds)

Colors are the first three slots of the reference categorical palette (validated: CVD
adjacent dE 9.2, normal-vision 27.6; the aqua slot is below 3:1 so every bar carries a value
label). Usage: ``python -m experiments.make_figures --output results/figures``.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiments.wind_profiles import wilson

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")          # blue, orange, aqua (slots 1-3, fixed order)
SHAPES = ("box", "cylinder", "ellipsoid", "rock")

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1.,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 9,
})


def read(path, keep=lambda r: True):
    with open(path, encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if keep(r)]


def rate(rows, outcome="qualified"):
    k, n = sum(int(r[outcome]) for r in rows), len(rows)
    low, high = wilson(k, n)
    return k / n, low, high, k, n


def grouped_bars(ax, groups, series, values, *, ylabel, ylim=(0, 1)):
    """values[s][g] = (rate, low, high, k, n). Bars 2 px apart, whiskers for the interval."""
    width = .8 / len(series)
    for s, (name, color) in enumerate(zip(series, SERIES)):
        xs = [g + (s - (len(series) - 1) / 2) * width for g in range(len(groups))]
        rates = [values[s][g][0] for g in range(len(groups))]
        ax.bar(xs, rates, width=width, color=color, edgecolor=SURFACE, linewidth=1.5, label=name, zorder=2)
        for x, (r, low, high, k, n) in zip(xs, values[s]):
            ax.plot([x, x], [low, high], color=INK2, linewidth=1, zorder=3)
            ax.text(x, high + .015, f"{k}/{n}", ha="center", va="bottom", fontsize=7.5, color=INK2, rotation=90)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.12), ncol=len(series))


def fig1(root, out):
    final = read(root / "final/trials_ball_final.csv", lambda r: r["camera"] == "normal")
    base = read(root / "final/trials_ball_baseline.csv")
    objects = read(root / "final/trials_objects.csv", lambda r: r["profile"] == "normal")
    pred = read(root / "perception_audit/trials_predictive_contact.csv", lambda r: r["variant"] == "pred_blind_d20")
    groups = ["Ball, calm", "Ball, steady wind", "Ball, gust", "Irregular objects"]
    values = [[], [], []]
    for profile in ("calm", "steady", "gust"):
        values[0].append(rate([r for r in base if r["profile"] == profile]))
        values[1].append(rate([r for r in final if r["wind_profile"] == profile]))
        values[2].append(rate([r for r in pred if r["task"] == "ball" and r["condition"] == profile]))
    values[0].append(rate([r for r in objects if r["method"] == "support"]))
    values[1].append(rate([r for r in objects if r["method"] == "support+lead115"]))
    values[2].append(rate([r for r in pred if r["task"] in SHAPES]))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    grouped_bars(ax, groups, ["Baseline", "Final, simulator truth after contact (upper bound)",
                              "Final, realizable (predictive contact, 20 ms, no tactile)"],
                 values, ylabel="Fully qualified catches")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.1), ncol=1)
    ax.set_title("Fully qualified catches on fresh seeds 4001–4012")
    fig.tight_layout()
    save(fig, out, "fig1_final_results")


def fig2(root, out):
    rows = read(root / "cushion/trials_dev.csv")
    leads = [("glove0.01", 0)] + [(f"glove0.01+lead{l}", l) for l in (20, 40, 70, 100, 130, 160, 200)]
    points = [(ms, rate([r for r in rows if r["method"] == m], "held")) for m, ms in leads]
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [ms for ms, _ in points]
    ys = [v[0] for _, v in points]
    ax.fill_between(xs, [v[1] for _, v in points], [v[2] for _, v in points], color=SERIES[0], alpha=.15, linewidth=0)
    ax.plot(xs, ys, color=SERIES[0], linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
            markeredgewidth=2, zorder=3)
    for ms, (r, _, _, k, n) in points:
        offset = (14, 2) if ms > 130 else (0, 9)      # clear of the falling segment
        ax.annotate(f"{100*r:.0f}%", (ms, r), textcoords="offset points", xytext=offset,
                    ha="left" if ms > 130 else "center", fontsize=8, color=INK2)
    ax.annotate("closure at contact\n(original)", (0, ys[0]), textcoords="offset points", xytext=(4, -30),
                fontsize=8, color=MUTED)
    ax.axvline(115, color=INK2, linewidth=1, zorder=1)
    ax.text(113, .03, "default 115 ms", rotation=90, ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xlabel("Finger closure starts this long before predicted arrival (ms)")
    ax.set_ylabel("Held")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("Early finger closure: held rate vs lead (stiffer hand contact, 384 throws each)")
    ax.text(0, -.2, "Development seeds 1301–1312, four objects; shaded band: Wilson 95 % interval. Past ~150 ms "
            "the fingers close before the object arrives.", transform=ax.transAxes, fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, out, "fig2_lead_sweep")


def fig3(root, out):
    old = read(root / "wind_rolling/trials_confirm_old.csv", lambda r: r["observer"] == "ls")
    roll = read(root / "wind_rolling/trials_confirm_rolling.csv", lambda r: r["hand"] == "original")
    fb = read(root / "wind_rolling/trials_fallback_confirm.csv")
    stages = ["Old pipeline", "Rolling pipeline", "+ wind estimate", "+ best-effort fallback"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for color, profile in zip(SERIES, ("calm", "steady", "gust")):
        sets = [[r for r in old if r["profile"] == profile],
                [r for r in roll if r["wind_profile"] == profile and r["observer"] == "track"],
                [r for r in roll if r["wind_profile"] == profile and r["observer"] == "wind"],
                [r for r in fb if r["wind_profile"] == profile]]
        stats = [rate(s) for s in sets]
        ax.plot(range(4), [s[0] for s in stats], color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, label=profile, zorder=3)
        for i, s in enumerate(stats[1:], 1):
            ax.annotate(f"{s[3]}", (i, s[0]), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=8, color=INK2)
        ax.annotate(f" {profile}", (3, stats[-1][0]), textcoords="offset points", xytext=(10, -3),
                    fontsize=9, color=INK, va="center")
    ax.text(-.25, .87, "Old pipeline: 0 in all three\nconditions (first-contact\nacceleration ≈23 rad/s²)",
            fontsize=8, color=INK2, va="top")
    ax.set_xticks(range(4), stages)
    ax.set_xlim(-.3, 3.6)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Fully qualified catches (of 96)")
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper left", ncol=3)
    ax.set_title("Ball catching under wind: effect of each pipeline change (fresh seeds 962–973)")
    fig.tight_layout()
    save(fig, out, "fig3_wind_stages")


def fig4(root, out):
    truth_ball = read(root / "final/trials_ball_final.csv", lambda r: r["camera"] == "normal")
    truth_obj = read(root / "final/trials_objects.csv", lambda r: r["profile"] == "normal" and r["method"] == "support+lead115")
    abl = read(root / "perception_audit/trials_tactile_ablation.csv") + read(root / "perception_audit/trials_predictive_contact.csv")
    variants = [("truth", "Truth after\ncontact"), ("d10", "+10 ms\ndetection"), ("d20", "+20 ms\ndetection"),
                ("blind", "No tactile\nforces"), ("hidden", "Object hidden\nafter contact"),
                ("pred_d0", "Predictive\ncontact"), ("pred_blind_d20", "Predictive +\n20 ms + no tactile")]
    tasks = [("Ball, calm", lambda r: r.get("task", "ball") == "ball" and (r.get("condition") or r.get("wind_profile")) == "calm"),
             ("Ball, wind", lambda r: r.get("task", "ball") == "ball" and (r.get("condition") or r.get("wind_profile")) in ("steady", "gust")),
             ("Irregular objects", lambda r: r.get("task") in SHAPES or r.get("shape") in SHAPES)]
    values = []
    for _, test in tasks:
        row = []
        for name, _ in variants:
            if name == "truth":
                pool = [r for r in truth_ball + truth_obj if test(r)]
            else:
                pool = [r for r in abl if r["variant"] == name and test(r)]
            row.append(rate(pool))
        values.append(row)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    grouped_bars(ax, [label for _, label in variants], [t for t, _ in tasks], values, ylabel="Fully qualified catches")
    ax.set_title("What full qualification needs: contact-sensing variants (final seeds, normal camera)")
    ax.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout()
    save(fig, out, "fig4_contact_ablation")


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    for make in (fig1, fig2, fig3, fig4):
        make(args.results, args.output)


if __name__ == "__main__":
    main()
