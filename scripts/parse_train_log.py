#!/usr/bin/env python3
"""Extract per-iteration training statistics from a SONIC training log (the rich panels that
train_agent_trl.py prints) into a CSV: iteration, mean reward, mean episode length, action noise,
tracking errors (Env/Metrics/motion/*), termination fractions and iteration time.

  python scripts/parse_train_log.py logs/train_<exp>_<run>.log [more logs] --out results/curves
Writes <out>/<run>.csv for each log (run = the part of the file name after train_<exp>_).
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ITER = re.compile(r"Learning iteration (\d+)")
FIELD = re.compile(r"^\W*([A-Za-z][\w/ .]*?):\s+(-?[\d.]+(?:e-?\d+)?)s?\s*\W*$")
KEEP = ("Mean rewards", "Mean length", "Mean action noise std", "Iteration time",
        "Env/Metrics/motion/", "Env/Episode_Termination/", "Env/Episode_Reward/")


def parse(path: pathlib.Path) -> list[dict]:
    rows, cur = [], None
    for raw in path.read_text(errors="replace").splitlines():
        line = ANSI.sub("", raw).strip("│ ")
        m = ITER.search(line)
        if m:
            if cur:
                rows.append(cur)
            cur = {"iteration": int(m.group(1))}
            continue
        if cur is None:
            continue
        f = FIELD.match(line)
        if f and f.group(1).startswith(KEEP):
            key = f.group(1).replace("Env/Metrics/motion/", "").replace("Env/Episode_Termination/", "term/")
            key = key.replace("Env/Episode_Reward/", "rew/").replace(" ", "_").lower()
            cur[key] = float(f.group(2))
    if cur:
        rows.append(cur)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/curves"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for log in args.logs:
        rows = parse(log)
        if not rows:
            print(f"{log}: no iterations found")
            continue
        run = re.sub(r"^train_sonic_p3_[^_]+_", "", log.stem)
        keys = ["iteration"] + sorted({k for r in rows for k in r} - {"iteration"})
        out = args.out / f"{run}.csv"
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        last = rows[-1]
        print(f"{out}: {len(rows)} iterations; last: reward {last.get('mean_rewards')}, "
              f"length {last.get('mean_length')}")


if __name__ == "__main__":
    main()
