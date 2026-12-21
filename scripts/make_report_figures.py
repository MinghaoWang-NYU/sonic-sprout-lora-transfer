#!/usr/bin/env python3
"""Figures for the course report (report/figures/), drawn from the saved results.

  fig_validation.pdf  validation success vs. training iteration, H2 and Sprout (results/eval_*.csv)
  fig_failures.pdf    failure rate by motion class (both robots) and root drift over time on Sprout
                      (results/failure_analysis.json, from scripts/failure_analysis.py)
  fig_frames.pdf      frames of one test clip on Sprout for B0, B2 and M1, cut from the rendered
                      test videos (scripts/render_rollouts.py); needs --frames <dir of PNG frames>

  python scripts/make_report_figures.py [--frames <dir>]
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"M1": "#257de0", "B1": "#f47230", "B2": "#00b894"}  # categorical slots 1-3
NAMES = {"M1": "M1: joint map + LoRA", "B1": "B1: full fine-tuning", "B2": "B2: from scratch"}
ROBOTS = {"h2": "Unitree H2", "sprout": "Fauna Sprout"}
SHORT = {"h2": "H2", "sprout": "Sprout"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.titlecolor": INK, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def read_eval(robot: str) -> dict[tuple[str, int], float]:
    """(run, iteration) -> validation success (%) from results/eval_<robot>.csv."""
    out = {}
    with open(ROOT / "results" / f"eval_{robot}.csv") as fh:
        for r in csv.DictReader(fh):
            if r["motions"] != "loco_val":
                continue
            run, _, it = r["model"].rpartition("_s")
            out[(run, int(it))] = float(r["success"])
    return out


def fig_validation() -> None:
    """Validation success vs. iteration; sized for one column of the two-column (IEEE) report."""
    iters = [250, 500, 1000, 1500, 2000]
    seeds = {"M1": ["m1", "m1_s1"], "B1": ["b1", "b1_s1"], "B2": ["b2", "b2_s1"]}
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.1), sharey=True)
    for ax, robot in zip(axes, ROBOTS):
        val = read_eval(robot)
        b0 = val[(f"{robot}_b0", 0)]
        for m in ("B2", "B1", "M1"):
            ys = np.array([[val[(f"{robot}_{s}", i)] for i in iters] for s in seeds[m]])
            x = np.array(iters)
            lo, hi, mean = ys.min(0), ys.max(0), ys.mean(0)
            if m != "B2":  # same weights as B0 before training: B0 is their iteration-0 point
                x, lo, hi, mean = (np.r_[0, x], np.r_[b0, lo], np.r_[b0, hi], np.r_[b0, mean])
            ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.18, linewidth=0)
            # B1 is drawn dashed on top of M1: the two curves overlap almost everywhere
            ax.plot(x, mean, color=COLORS[m], linewidth={"M1": 2.2, "B1": 1.2, "B2": 1.5}[m],
                    linestyle="--" if m == "B1" else "-", marker="o",
                    markersize={"M1": 3.0, "B1": 2.0, "B2": 2.6}[m], label=NAMES[m],
                    zorder={"M1": 2, "B1": 3, "B2": 2}[m])
        ax.plot([0], [b0], marker="o", markersize=4.0, color=INK2, linestyle="none", zorder=4,
                label="B0: zero-shot")
        ax.set_title(ROBOTS[robot], loc="left", fontweight="bold", fontsize=7.5)
        ax.set_xlim(-80, 2080)
        ax.set_xticks([0, 1000, 2000])
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Training iteration")
        style(ax)
    axes[0].set_ylabel("Validation success (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(NAMES[m]) for m in ("M1", "B1", "B2")] + [labels.index("B0: zero-shot")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
               ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01), fontsize=6.5,
               columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=0.6)
    fig.savefig(OUT / "fig_validation.pdf")
    plt.close(fig)


CLASS_ORDER = ["steady walk", "start walking", "stop walking", "turn then walk", "turn in place",
               "arc walk"]
FAIL_COLS = [("b2", "B2"), ("m2", "M2"), ("m1_sa", "S-a"), ("m1_sb", "S-b"), ("b1", "B1"),
             ("m1", "M1")]


def fig_failures() -> None:
    """(a, b) test failure rate per motion class and run (seed 0), (c) root drift on Sprout."""
    res = json.loads((ROOT / "results" / "failure_analysis.json").read_text())
    blues = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0",
                                                       "#1757ac", "#0e3d7e"])
    fig = plt.figure(figsize=(6.5, 1.85))
    bottom, height = 0.15, 0.7
    boxes = {"h2": [0.155, bottom, 0.235, height], "sprout": [0.405, bottom, 0.235, height]}
    for k, robot in enumerate(ROBOTS):
        ax = fig.add_axes(boxes[robot])
        rate = np.array([[100.0 * res[f"{robot}_{run}"]["by_class"][c][1]
                          / res[f"{robot}_{run}"]["by_class"][c][0] for run, _ in FAIL_COLS]
                         for c in CLASS_ORDER])
        ax.imshow(rate, cmap=blues, vmin=0, vmax=100, aspect="auto")
        for i in range(rate.shape[0]):
            for j in range(rate.shape[1]):
                v = rate[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if v >= 50 else INK)
        n = [res[f"{robot}_m1"]["by_class"][c][0] for c in CLASS_ORDER]
        ax.set_xticks(range(len(FAIL_COLS)))
        ax.set_xticklabels([name for _, name in FAIL_COLS], fontsize=6.8)
        ax.set_yticks(range(len(CLASS_ORDER)))
        ax.set_yticklabels([f"{c} ({k_})" for c, k_ in zip(CLASS_ORDER, n)] if k == 0 else [],
                           fontsize=6.8)
        ax.tick_params(length=0, pad=2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"({'ab'[k]}) {SHORT[robot]}: failure rate (%)", loc="left", fontsize=7.5,
                     fontweight="bold")

    ax = fig.add_axes([0.735, bottom + 0.08, 0.235, height - 0.08])
    series = [("m1", "M1", COLORS["M1"], "-"), ("b1", "B1", COLORS["B1"], "-"),
              ("b2", "B2", COLORS["B2"], "-"), ("m1_sb", "S-b", INK2, "--")]
    ends = {}
    for run, label, color, ls in series:
        r = res[f"sprout_{run}"]
        t, d, alive = (np.array(r["drift_t_s"]), np.array(r["drift_mean_m"], dtype=float),
                       np.array(r["drift_clips_alive"]))
        keep = (alive >= 40) & (t <= 8)  # mean over clips still tracked; >= 40 clips per point
        ax.plot(t[keep], d[keep], color=color, linestyle=ls, linewidth=2.0 if run == "m1" else 1.4)
        ends[label] = (t[keep][-1], d[keep][-1])
    nudge = {"M1": 0.06, "B1": -0.06} if abs(ends["M1"][1] - ends["B1"][1]) < 0.12 else {}
    for label, (x, y) in ends.items():
        ax.text(x + 0.2, y + nudge.get(label, 0.0), label, color=INK, fontsize=6.5, va="center")
    ax.set_xlim(0, 8.6)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xlabel("Time in clip (s)", labelpad=1)
    ax.set_ylabel("Mean root drift (m)", labelpad=2)
    ax.set_title("(c) Sprout: root drift", loc="left", fontsize=7.5, fontweight="bold")
    style(ax)
    fig.savefig(OUT / "fig_failures.pdf")
    plt.close(fig)


def fig_frames(frames: pathlib.Path) -> None:
    """Three runs x three times; each panel is a fixed crop around the robot (no caption bar)."""
    from PIL import Image

    rows = [("sprout_b0", "B0 zero-shot", 1.32), ("sprout_b2", "B2 from scratch", 1.78),
            ("sprout_m1", "M1 map + LoRA", None)]
    times = ["0.6", "1.3", "1.8"]
    fig, axes = plt.subplots(1, 9, figsize=(6.5, 1.72), gridspec_kw={"wspace": 0.04})
    for r, (run, name, lost) in enumerate(rows):
        for c, t in enumerate(times):
            ax = axes[3 * r + c]
            im = Image.open(frames / f"{run}_t{t}.png").convert("RGB")
            ax.imshow(np.asarray(im.crop((212, 97, 384, 333))))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            gone = lost is not None and float(t) > lost
            ax.set_xlabel(f"lost at {lost:.2f} s" if gone else f"t = {t} s", fontsize=6.5,
                          color="#dc3c3d" if gone else INK2, labelpad=2)
            if c == 1:
                ax.set_title(name, fontsize=7.5, fontweight="bold", pad=3)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.12)
    fig.savefig(OUT / "fig_frames.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", type=pathlib.Path, help="PNG frames <run>_t<time>.png for fig_frames")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_validation()
    fig_failures()
    if args.frames:
        fig_frames(args.frames)


if __name__ == "__main__":
    main()
