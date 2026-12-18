"""Compare two sets of retargeted robot CSVs clip by clip (same relative paths): frame counts,
root position (cm), root rotation (deg) and per-joint angle (deg) differences.
  python scripts/compare_retarget_csv.py <dir A> <dir B> [--per-joint]"""
import argparse
import os

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--per-joint", action="store_true")
    args = ap.parse_args()
    rows, per_joint = [], []
    for root, _, files in os.walk(args.a):
        for f in sorted(files):
            if not f.endswith(".csv"):
                continue
            rel = os.path.relpath(os.path.join(root, f), args.a)
            pb = os.path.join(args.b, rel)
            if not os.path.exists(pb):
                print("missing in B:", rel)
                continue
            A, B = pd.read_csv(os.path.join(root, f)), pd.read_csv(pb)
            jA = {c[:-4] if c.endswith("_dof") else c: c for c in A.columns[7:]}
            jB = {c[:-4] if c.endswith("_dof") else c: c for c in B.columns[7:]}
            common = [j for j in jA if j in jB]
            T = min(len(A), len(B))
            root_pos = np.abs(A.iloc[:T, 1:4].to_numpy() - B.iloc[:T, 1:4].to_numpy())
            root_rot = np.abs(A.iloc[:T, 4:7].to_numpy() - B.iloc[:T, 4:7].to_numpy())
            root_rot = np.minimum(root_rot, 360 - root_rot)
            dj = np.abs(A[[jA[j] for j in common]].to_numpy()[:T] - B[[jB[j] for j in common]].to_numpy()[:T])
            rows.append((rel, len(A), len(B), root_pos.mean(), root_rot.mean(), dj.mean(), dj.max()))
            per_joint.append(pd.Series(dj.mean(0), index=common))
    print(f"{'clip':60s} {'T_A':>6s} {'T_B':>6s} {'root cm':>8s} {'rot deg':>8s} {'joint deg':>9s} {'max':>7s}")
    for r in rows:
        print(f"{r[0][:60]:60s} {r[1]:6d} {r[2]:6d} {r[3]:8.3f} {r[4]:8.3f} {r[5]:9.3f} {r[6]:7.2f}")
    if args.per_joint and per_joint:
        print(pd.concat(per_joint, axis=1).mean(1).round(3).to_string())


if __name__ == "__main__":
    main()
