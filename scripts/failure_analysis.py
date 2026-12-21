#!/usr/bin/env python3
"""Failure analysis of the recorded test-set rollouts (p3/sonic_hooks.py: record_rollouts).

For every run it reads $P3_DATA/rollouts/<run>/clips/*.npz and reports
  * per clip: success or failure, the clip's motion class (from lists/loco_clips.csv), how long
    the clip was tracked, and for a failure the robot's state at the last tracked frame (body tilt,
    root height relative to the reference, horizontal distance from the reference root);
  * per run: success by motion class, the per-joint mean absolute angle error over all tracked
    frames, and the mean horizontal root drift from the reference over time.

  python scripts/failure_analysis.py --data $P3_DATA --runs sprout_b0 sprout_m1 sprout_b1 \
      --out results/failure_analysis.json
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re

import numpy as np

CLASSES = ("steady walk", "start walking", "stop walking", "turn then walk", "turn in place",
           "arc walk", "idle transition")


def motion_class(content_name: str) -> str:
    """Coarse motion class from a BONES-SEED content name (mirrored clips end in _M)."""
    n = re.sub(r"_M$", "", content_name)
    if n.startswith("idle_turn"):
        return "turn in place"
    if n.startswith("turn_walk"):
        return "turn then walk"
    if n.startswith("walk_arc"):
        return "arc walk"
    if "_start" in n:
        return "start walking"
    if "_stop" in n:
        return "stop walking"
    if n.startswith("idle"):
        return "idle transition"
    return "steady walk"


def tilt_deg(q_wxyz: np.ndarray) -> float:
    """Angle between the body's up axis and the world's up axis (quaternion w, x, y, z)."""
    _, x, y, _ = q_wxyz
    up_z = 1.0 - 2.0 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0))))


def analyse_run(clip_dir: pathlib.Path, classes: dict[str, str], t_bins: np.ndarray) -> dict:
    clips: dict[str, dict] = {}
    err_sum, frames, names = None, 0, None
    drift_sum = np.zeros(len(t_bins))
    drift_n = np.zeros(len(t_bins))
    for f in sorted(clip_dir.glob("*.npz")):
        z = np.load(f)
        name = str(z["clip"])
        names = [str(s) for s in z["joint_names"]]
        T, steps, dt = len(z["robot_root_pos"]), int(z["clip_steps"]), float(z["dt"])
        lost = bool(z["tracking_lost"])
        drift = np.linalg.norm(z["robot_root_pos"][:, :2] - z["ref_root_pos"][:, :2], axis=1)
        rec = {"class": classes.get(name, "unknown"), "success": not lost,
               "tracked_frac": T / steps, "tracked_s": T * dt, "final_drift_m": float(drift[-1])}
        if lost:
            rec["tilt_deg"] = tilt_deg(z["robot_root_quat"][-1])
            rec["height_ratio"] = float(z["robot_root_pos"][-1, 2] / z["ref_root_pos"][-1, 2])
        clips[name] = rec
        e = np.abs(z["robot_joint_pos"] - z["ref_joint_pos"]).sum(axis=0)
        err_sum = e if err_sum is None else err_sum + e
        frames += T
        alive = t_bins / dt < T
        idx = (t_bins[alive] / dt).astype(int)
        drift_sum[alive] += drift[idx]
        drift_n[alive] += 1

    fails = [c for c in clips.values() if not c["success"]]
    by_class = {k: [0, 0] for k in CLASSES}
    for c in clips.values():
        by_class.setdefault(c["class"], [0, 0])
        by_class[c["class"]][0] += 1
        by_class[c["class"]][1] += 0 if c["success"] else 1
    ok = [c["final_drift_m"] for c in clips.values() if c["success"]]
    return {
        "n": len(clips),
        "success_rate": 100.0 * (len(clips) - len(fails)) / len(clips),
        "by_class": by_class,  # class -> [clips, failures]
        "fail_tracked_s": [c["tracked_s"] for c in fails],
        "fail_tilt_deg": [c["tilt_deg"] for c in fails],
        "fail_height_ratio": [c["height_ratio"] for c in fails],
        "joint_mae_deg": dict(zip(names, np.degrees(err_sum / frames).round(3).tolist())),
        "drift_t_s": t_bins.tolist(),
        "drift_mean_m": np.where(drift_n > 0, drift_sum / np.maximum(drift_n, 1), np.nan).round(4).tolist(),
        "drift_clips_alive": drift_n.astype(int).tolist(),
        "final_drift_success_mean_m": float(np.mean(ok)) if ok else None,
        "clips": clips,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, required=True, help="$P3_DATA")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    lists = args.data / "lists"
    with open(lists / "loco_clips.csv") as fh:
        by_move = {r["move_name"]: motion_class(r["content_name"]) for r in csv.DictReader(fh)}
    # Rollouts are keyed by the motion file's stem; the lists give stems and move names line by line.
    classes = dict(by_move)
    for split in ("train", "val", "test"):
        moves = (lists / f"loco_{split}.txt").read_text().split()
        for kind in ("bvh", "g1"):
            members = (lists / f"loco_{split}_{kind}_members.txt").read_text().split()
            classes.update({pathlib.Path(p).stem: by_move[m] for m, p in zip(moves, members)})
    t_bins = np.arange(0.0, 20.01, 1.0)
    result = {run: analyse_run(args.data / "rollouts" / run / "clips", classes, t_bins)
              for run in args.runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))

    for run, r in result.items():
        fails = r["fail_tracked_s"]
        line = f"{run:16s} n={r['n']} success={r['success_rate']:5.1f}%"
        if fails:
            line += (f" | failures: tracked median {np.median(fails):4.1f} s,"
                     f" tilt median {np.median(r['fail_tilt_deg']):5.1f} deg,"
                     f" height ratio median {np.median(r['fail_height_ratio']):4.2f}")
        print(line)
        print("    " + ", ".join(f"{k}: {f}/{n}" for k, (n, f) in r["by_class"].items() if n))


if __name__ == "__main__":
    main()
