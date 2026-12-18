#!/usr/bin/env python3
"""Report figures (English text) from the training curves and evaluation summaries.

  python scripts/plot_results.py --robot h2 --runs h2_m1 h2_b1 h2_m3 h2_b2 \
      [--curves results/curves] [--eval results/eval_h2.csv] [--out results/figures]

Writes, for the robot:
  <robot>_training.png/pdf   mean episode length and mean episode return per iteration (two panels;
                             SONIC logs both over the last 100 finished episodes), each smoothed by a
                             trailing median over 25 iterations
  <robot>_checkpoints.png/pdf  validation success rate and MPJPE-L at each saved checkpoint
Each method keeps one colour in every figure (METHODS below); the zero-shot adapter (B0) is a
dashed reference line. Episode length is converted from control steps (50 Hz) to seconds.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# fixed method -> colour (validated categorical slots, light surface), never by rank
METHODS = {
    "m1": ("M1: joint map + LoRA", "#257de0"),
    "b1": ("B1: joint map + full fine-tuning", "#f47230"),
    "m3": ("M3: learnable map + LoRA", "#00b894"),
    "b2": ("B2: joint map, from scratch", "#6a4ce2"),
    "m2": ("M2: random adapter + LoRA", "#ee7fac"),
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CONTROL_HZ = 50.0


def method_of(run: str) -> str:
    m = re.search(r"_(m\d|b\d)(?:_|$)", run)
    return m.group(1) if m else run


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)


def end_label(ax, x, y, text):
    """Name the line at its end in text colour; the line itself carries the hue."""
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8, color=TEXT)


def shared_legend(fig, ax, n):
    """One legend for both panels, centred under them, so it never covers data."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(n, 3), frameon=False,
               fontsize=8, labelcolor=TEXT)


def read_curve(path: pathlib.Path):
    rows = list(csv.DictReader(path.open()))
    it = [int(r["iteration"]) for r in rows]
    get = lambda k: [float(r[k]) if r.get(k) not in (None, "") else float("nan") for r in rows]  # noqa: E731
    return it, get("mean_length"), get("mean_rewards")


def smooth(v, k=25):
    """Trailing median over k iterations: robust to single-iteration spikes (a simulation blow-up in
    one environment once logged an episode return of -73,887 against ~17 around it)."""
    out = []
    for i in range(len(v)):
        w = sorted(x for x in v[max(0, i - k + 1):i + 1] if x == x)
        out.append(w[len(w) // 2] if len(w) % 2 else 0.5 * (w[len(w) // 2 - 1] + w[len(w) // 2])
                   if w else float("nan"))
    return out


def training_figure(robot, runs, curves_dir, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    drawn = []
    for run in runs:
        p = curves_dir / f"{run}.csv"
        if not p.exists():
            continue
        it, length, reward = read_curve(p)
        name, color = METHODS.get(method_of(run), (run, "#888888"))
        for ax, y in ((axes[0], [v / CONTROL_HZ for v in length]), (axes[1], reward)):
            ys = smooth(y)
            ax.plot(it, ys, color=color, linewidth=2, label=name)
            end_label(ax, it[-1], ys[-1], name.split(":")[0])
        drawn.append(run)
    if not drawn:
        plt.close(fig)
        return None
    style(axes[0], f"{robot.upper()}: episode length during training", "iteration",
          "mean episode length (s)")
    style(axes[1], f"{robot.upper()}: episode return during training", "iteration",
          "episode return (mean of last 100)")
    if len(drawn) > 1:
        shared_legend(fig, axes[0], len(drawn))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{robot}_training.{ext}", dpi=200)
    plt.close(fig)
    return out / f"{robot}_training.png"


def checkpoint_figure(robot, runs, eval_csv, out):
    if not eval_csv.exists():
        return None
    rows = list(csv.DictReader(eval_csv.open()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    drawn = []
    b0 = [r for r in rows if r["model"].endswith("_b0_s0") and r["motions"] == "loco_val"]
    for run in runs:
        # model = <run>_s<step>; match the run exactly (h2_m1 must not take h2_m1_s1 or h2_m1_sa)
        pts = sorted((int(r["model"].rpartition("_s")[2]), float(r["success"]), float(r["mpjpe_l"]))
                     for r in rows if r["model"].rpartition("_s")[0] == run
                     and r["model"].rpartition("_s")[2].isdigit() and r["motions"] == "loco_val")
        if not pts:
            continue
        name, color = METHODS.get(method_of(run), (run, "#888888"))
        x = [p[0] for p in pts]
        for ax, y in ((axes[0], [p[1] for p in pts]), (axes[1], [p[2] for p in pts])):
            ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, label=name)
            end_label(ax, x[-1], y[-1], name.split(":")[0])
        drawn.append(run)
    if not drawn:
        plt.close(fig)
        return None
    if b0:
        for ax, v, unit in ((axes[0], float(b0[0]["success"]), "%"), (axes[1], float(b0[0]["mpjpe_l"]), " mm")):
            ax.axhline(v, color=TEXT2, linewidth=1.2, linestyle=(0, (6, 4)))
            ax.annotate(f"B0 zero-shot {v:.1f}{unit}", (0.0, v), xycoords=("axes fraction", "data"),
                        xytext=(4, 4), textcoords="offset points", ha="left", fontsize=8, color=TEXT2)
    style(axes[0], f"{robot.upper()}: validation success rate", "training iterations", "success rate (%)")
    style(axes[1], f"{robot.upper()}: validation tracking error", "training iterations",
          "MPJPE, root-relative (mm)")
    axes[0].set_ylim(-3, 103)
    if len(drawn) > 1:
        shared_legend(fig, axes[0], len(drawn))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{robot}_checkpoints.{ext}", dpi=200)
    plt.close(fig)
    return out / f"{robot}_checkpoints.png"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--curves", type=pathlib.Path, default=pathlib.Path("results/curves"))
    ap.add_argument("--eval", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    eval_csv = args.eval or pathlib.Path(f"results/eval_{args.robot}.csv")
    for f in (training_figure(args.robot, args.runs, args.curves, args.out),
              checkpoint_figure(args.robot, args.runs, eval_csv, args.out)):
        if f:
            print("wrote", f)


if __name__ == "__main__":
    main()
