#!/usr/bin/env python3
"""Watch the queued transfer runs until all have finished, refreshing results as each one ends.

run_transfer.sh already evaluates a run right after its training: the validation clips at every
saved checkpoint, then the test clips at the last one. Every few minutes this monitor
  - refreshes the robot's curves, evaluation table and figures (scripts/collect_results.sh) as soon
    as one of its runs has finished;
  - re-queues, once, a run that ended without its test evaluation (a crash): the claim folder is
    renamed <run>.failed-<time>, so the next free worker takes the run again; if the run's last
    checkpoint exists, <run>.evalonly tells that worker to repeat only the evaluation;
  - flags a run whose logs have not changed for 20 minutes (it kills nothing);
  - writes logs/status.md, one row per run, and prints events (tee'd into logs/monitor.log).
It stops once every run has finished or been given up.

  python scripts/monitor.py [--every 5] [--once] [--extra RUN:EXP:ITERS] QUEUE [QUEUE ...]
--extra watches a run started outside the queues (e.g. h2_m1:sonic_p3_h2:2000); it is never
re-queued. --once does one round (no actions on runs that were already finished) and exits.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import time
import traceback
from pathlib import Path

P3 = Path(os.environ["P3"])
DATA = Path(os.environ["P3_DATA"])
JOBS = DATA / "jobs"
EVAL = DATA / "eval"
LOGS = P3 / "logs"
STALL_MINUTES = 20
FINAL = ("done", "gave up")


def stamp() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def event(msg: str) -> None:
    print(f"[monitor] {stamp()} {msg}", flush=True)


def read_queue(path: Path) -> list[dict]:
    runs = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        runs.append({"run": parts[0], "exp": parts[1], "iters": int(parts[3]), "queued": True})
    return runs


def robot_of(exp: str) -> str:
    return exp.removeprefix("sonic_p3_")


def eval_dirs(run: str) -> dict[int, Path]:
    """Step -> evaluation folder of this run only (h2_m1 must not pick up h2_m1_s1's folders)."""
    out = {}
    for d in EVAL.glob(f"{run}_s*"):
        m = re.fullmatch(rf"{re.escape(run)}_s(\d+)", d.name)
        if m:
            out[int(m.group(1))] = d
    return out


def metric(run: str, step: int, split: str):
    p = EVAL / f"{run}_s{step}" / split / "metrics_eval.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    sr, mp = m.get("eval/success/success_rate"), m.get("eval/all/mpjpe_l")
    if sr is None or mp is None:
        return None
    return 100.0 * float(sr), float(mp)


def attempt_lines(run: str) -> list[str]:
    """Lines of logs/transfer_<run>.log from the latest start of this run on."""
    p = LOGS / f"transfer_{run}.log"
    if not p.exists():
        return []
    lines = p.read_text(errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if f" {run}: exp=" in line]
    return lines[starts[-1]:] if starts else []


def train_iteration(exp: str, run: str):
    p = LOGS / f"train_{exp}_{run}.log"
    if not p.exists():
        return None
    with p.open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 400_000))
        tail = f.read().decode(errors="replace")
    its = re.findall(r"Learning iteration (\d+)", tail)
    return int(its[-1]) if its else None


def last_checkpoint_exists(exp: str, run: str, iters: int) -> bool:
    dirs = sorted(DATA.glob(f"runs/*/manager/universal_token/all_modes/{exp}_{run}-*"),
                  key=lambda d: d.stat().st_mtime)
    return bool(dirs) and (dirs[-1] / f"model_step_{iters:06d}.pt").exists()


def last_activity(exp: str, run: str) -> float:
    paths = [LOGS / f"train_{exp}_{run}.log", LOGS / f"transfer_{run}.log",
             JOBS / f"{run}.claimed" / "info"]
    for d in eval_dirs(run).values():
        paths += list(d.glob("*/eval.log"))
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def state_of(r: dict) -> dict:
    run, exp = r["run"], r["exp"]
    st = {"state": "", "gpu": "", "progress": "", "idle": 0.0}
    claim = JOBS / f"{run}.claimed"
    if r["queued"]:
        if not claim.exists():
            return {**st, "state": "queued"}
        info = (claim / "info").read_text() if (claim / "info").exists() else ""
        g = re.search(r"gpu=(\S+)", info)
        st["gpu"] = g.group(1) if g else ""
        ended = "end=" in info
    else:
        ended = any(line.rstrip().endswith(f"{run}: done") for line in attempt_lines(run))
    if ended:
        if metric(run, r["iters"], "loco_test") is not None:
            return {**st, "state": "done"}
        retried = r["queued"] and any(JOBS.glob(f"{run}.failed-*"))
        return {**st, "state": "gave up" if retried or not r["queued"] else "failed"}
    lines = attempt_lines(run)
    if any(" trained -> " in line for line in lines):
        done_steps = sorted(s for s in eval_dirs(run) if metric(run, s, "loco_val"))
        st["progress"] = "evaluating" + (f" (validation up to step {done_steps[-1]})" if done_steps else "")
    else:
        it = train_iteration(exp, run)
        st["progress"] = f"iteration {it}/{r['iters']}" if it is not None and r["iters"] else "starting"
    st["idle"] = (time.time() - last_activity(exp, run)) / 60.0
    st["state"] = "stalled" if st["idle"] > STALL_MINUTES else "running"
    return st


def collect(robot: str) -> None:
    res = subprocess.run(["bash", str(P3 / "scripts" / "collect_results.sh"), robot],
                         capture_output=True, text=True)
    wrote = [line for line in res.stdout.splitlines() if line.startswith("wrote")]
    if res.returncode != 0:
        event(f"collect_results.sh {robot} failed: {(res.stderr or res.stdout).strip()[-300:]}")
    else:
        event(f"results refreshed for {robot}" + (f" ({'; '.join(wrote)})" if wrote else ""))


def fmt(v) -> str:
    return "" if v is None else f"{v:.1f}"


def write_status(rows: list[tuple[dict, dict]]) -> None:
    counts = {}
    for _, st in rows:
        counts[st["state"]] = counts.get(st["state"], 0) + 1
    out = [f"# Transfer runs (updated {stamp()})", "",
           ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) + ". Validation: the latest "
           "evaluated checkpoint; test: the last checkpoint.", "",
           "| run | robot | state | GPU | progress | val step | val success (%) | val MPJPE-L (mm) "
           "| test success (%) | test MPJPE-L (mm) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r, st in rows:
        steps = sorted(s for s in eval_dirs(r["run"]) if metric(r["run"], s, "loco_val"))
        val = metric(r["run"], steps[-1], "loco_val") if steps else None
        test = metric(r["run"], r["iters"], "loco_test")
        out.append(f"| {r['run']} | {robot_of(r['exp'])} | {st['state']} | {st['gpu']} | "
                   f"{st['progress']} | {steps[-1] if steps else ''} | {fmt(val and val[0])} | "
                   f"{fmt(val and val[1])} | {fmt(test and test[0])} | {fmt(test and test[1])} |")
    tmp = LOGS / "status.md.tmp"
    tmp.write_text("\n".join(out) + "\n")
    os.replace(tmp, LOGS / "status.md")


def one_round(args, seen: dict[str, str], first: bool) -> list[tuple[dict, dict]]:
    runs = [r for q in args.queues for r in read_queue(q)]
    for e in args.extra:
        run, exp, iters = e.split(":")
        runs.append({"run": run, "exp": exp, "iters": int(iters), "queued": False})
    rows, refresh = [], set()
    for r in runs:
        run = r["run"]
        st = state_of(r)
        prev = seen.get(run)
        if st["state"] != prev:
            where = f" on GPU {st['gpu']}" if st["gpu"] else ""
            if st["state"] == "done" and not first:
                test = metric(run, r["iters"], "loco_test")
                event(f"{run} trained and evaluated: test success {test[0]:.1f}%, "
                      f"MPJPE-L {test[1]:.1f} mm")
                refresh.add(robot_of(r["exp"]))
            elif st["state"] == "failed":
                trained = last_checkpoint_exists(r["exp"], run, r["iters"])
                if trained:
                    (JOBS / f"{run}.evalonly").touch()
                dst = JOBS / f"{run}.failed-{dt.datetime.now():%Y%m%d_%H%M%S}"
                (JOBS / f"{run}.claimed").rename(dst)
                event(f"{run} ended without its test evaluation{where}; re-queued "
                      + ("for evaluation only (its last checkpoint exists)" if trained else "from scratch")
                      + f" (claim kept as {dst.name}; see logs/transfer_{run}.log)")
                st = {**st, "state": "queued", "gpu": ""}
            elif st["state"] == "gave up":
                event(f"{run} ended without its test evaluation again{where}; left for a manual check")
            elif st["state"] == "stalled":
                event(f"{run}: no log change for {st['idle']:.0f} min ({st['progress']}){where}")
            elif st["state"] == "running" and prev in (None, "queued") and not first:
                event(f"{run} started{where}")
        seen[run] = st["state"]
        rows.append((r, st))
    for robot in sorted(refresh):
        collect(robot)
    write_status(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queues", nargs="+", type=Path)
    ap.add_argument("--every", type=float, default=5.0, help="minutes between rounds")
    ap.add_argument("--extra", action="append", default=[],
                    help="RUN:EXP:ITERS started outside the queues (repeat the option for more)")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    seen: dict[str, str] = {}
    first = True
    if not args.once:
        event(f"watching {', '.join(str(q) for q in args.queues)}"
              + (f" + {', '.join(args.extra)}" if args.extra else "") + f", every {args.every:g} min")
    while True:
        try:
            rows = one_round(args, seen, first)
        except Exception:  # keep watching; a half-written file is read again next round
            event("round failed:\n" + traceback.format_exc())
            rows = None
        if args.once:
            break
        if rows and all(st["state"] in FINAL for _, st in rows):
            for robot in sorted({robot_of(r["exp"]) for r, _ in rows}):
                collect(robot)
            event("every run has finished; stopping")
            break
        first = False
        time.sleep(args.every * 60)


if __name__ == "__main__":
    main()
