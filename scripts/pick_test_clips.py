#!/usr/bin/env python3
"""Choose the test clips to render for every run (scripts/render_rollouts.py): clips spread evenly
over the sorted test set, plus the clips on which most of the given reference runs lost tracking.

  python scripts/pick_test_clips.py --rollouts $P3_DATA/rollouts --runs h2_m1 h2_b1 ... \
      [--even 6] [--hard 4]
Prints one clip file name (<clip>.npz) per line.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rollouts", type=pathlib.Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="runs whose failures define hard clips")
    ap.add_argument("--even", type=int, default=6)
    ap.add_argument("--hard", type=int, default=4)
    args = ap.parse_args()
    clips = sorted(p.name for p in (args.rollouts / args.runs[0] / "clips").glob("*.npz"))
    step = len(clips) / args.even
    chosen = [clips[int((k + 0.5) * step)] for k in range(args.even)]
    lost = {c: 0 for c in clips}
    for run in args.runs:
        for c in clips:
            f = args.rollouts / run / "clips" / c
            if f.exists() and bool(np.load(f)["tracking_lost"]):
                lost[c] += 1
    hard = [c for c in sorted(clips, key=lambda c: (-lost[c], c)) if lost[c] > 0 and c not in chosen]
    for c in chosen + hard[:args.hard]:
        print(c)


if __name__ == "__main__":
    main()
