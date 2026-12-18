"""Print the main tracking metrics of one or more metrics_eval.json files (from scripts/eval.sh)
as a table; with --csv, also write the table to a CSV file.

  python scripts/summarize_eval.py data/eval/*/*/metrics_eval.json [--csv results/eval.csv]

Columns: success rate and progress over all clips; MPJPE (global, root-relative,
Procrustes-aligned) in mm, velocity and acceleration errors, and the feet-only global MPJPE,
all averaged over every frame of every clip ("all"), as SONIC's evaluation reports them."""

import argparse
import csv
import json
from pathlib import Path

COLUMNS = [
    ("success", "eval/success/success_rate", 100.0),
    ("progress", "eval/success/progress_rate", 100.0),
    ("mpjpe_g", "eval/all/mpjpe_g", 1.0),
    ("mpjpe_l", "eval/all/mpjpe_l", 1.0),
    ("mpjpe_pa", "eval/all/mpjpe_pa", 1.0),
    ("vel", "eval/all/vel_dist", 1.0),
    ("accel", "eval/all/accel_dist", 1.0),
    ("mpjpe_g_foot", "eval/all/mpjpe_g_foot", 1.0),
]


def load_row(path: Path) -> dict:
    m = json.loads(path.read_text())
    n = len(m.get("eval/all_metrics_dict", {}).get("terminated", []))
    # <eval root>/<model>/<motion set>/metrics_eval.json
    row = {"model": path.parent.parent.name, "motions": path.parent.name, "clips": n}
    for name, key, scale in COLUMNS:
        v = m.get(key)
        row[name] = None if v is None else float(v) * scale
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()
    rows = [load_row(f) for f in args.files if f.exists()]
    head = ["model", "motions", "clips"] + [c[0] for c in COLUMNS]
    print("  ".join(f"{h:>14}" for h in head))
    for r in rows:
        cells = [f"{r[h]:>14.2f}" if isinstance(r[h], float) else f"{str(r[h]):>14}" for h in head]
        print("  ".join(cells))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=head)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
