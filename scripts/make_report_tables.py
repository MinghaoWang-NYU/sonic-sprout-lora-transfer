#!/usr/bin/env python3
"""Write report/all_results.tex: every run's test metrics from results/eval_*.csv.

  python scripts/make_report_tables.py
"""

from __future__ import annotations

import csv
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAMES = {"b0": "B0", "b1": "B1", "b1_s1": "B1 s1", "b2": "B2", "b2_s1": "B2 s1", "m1": "M1",
         "m1_s1": "M1 s1", "m3": "M3", "m2": "M2", "m1_r4": "M1 $r=4$", "m1_r8": "M1 $r=8$",
         "m1_r32": "M1 $r=32$", "m1_sa": "S-a", "m1_sb": "S-b"}
ROBOTS = [("g1", "G1"), ("h2", "H2"), ("h2p3", "H2 (our pipeline)"), ("sprout", "Sprout")]
G1_NAMES = {"g1_release": "released SONIC", "g1_identity_adapter_mass15": "identity map"}
G1_ORDER = list(G1_NAMES.values())


def main() -> None:
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Robot & Run & Success (\%) & Progress (\%) & MPJPE-G & MPJPE-L & PA-MPJPE \\",
             r"\midrule"]
    for robot, label in ROBOTS:
        rows = []
        with open(ROOT / "results" / f"eval_{robot}.csv") as fh:
            for r in csv.DictReader(fh):
                if r["motions"] != "loco_test":
                    continue
                if robot == "g1":
                    name = G1_NAMES.get(r["model"])
                else:
                    run = r["model"].rpartition("_s")[0].removeprefix(f"{robot}_")
                    name = NAMES.get(run)
                if name is None:
                    continue
                rows.append(((G1_ORDER if robot == "g1" else list(NAMES.values())).index(name), name, r))
        for k, (_, name, r) in enumerate(sorted(rows, key=lambda x: x[0])):
            cells = [f"{float(r[c]):.1f}" for c in ("success", "progress", "mpjpe_g", "mpjpe_l",
                                                     "mpjpe_pa")]
            lines.append(" & ".join([label if k == 0 else "", name] + cells) + r" \\")
        lines.append(r"\midrule" if robot != ROBOTS[-1][0] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (ROOT / "report" / "all_results.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
