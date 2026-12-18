#!/usr/bin/env python3
"""Draft the G1 -> target joint map (configs/mapping/*.yaml) and check it two independent ways.

1. Kinematics: put G1 in its all-zero pose and the target in its calibration pose -- the pose
   that matches G1's zero pose (= SOMA's zero pose), i.e. the retarget spec's zero_pose
   (--target-pose; all zeros without it) -- and compare each joint pair's rotation axis in the
   world frame. Parallel axes give sign +1, anti-parallel -1; anything else means the joints do
   not correspond.
2. Paired retargets (optional): the same human clips retargeted to both robots (same relative CSV
   paths). For each pair, fit q_target = sign * q_g1 + offset over all frames and report the
   correlation and residual. With --suggest, also list for every G1 joint the target joint whose
   angle correlates best, to find pairs for robots with different joint names.

Pairs come from --pairs (a YAML {g1_joint: target_joint or null}) or, without it, from equal
names. Offsets written to the YAML are the target's calibration angles (--offset pose, default;
0 for joints the calibration pose leaves at zero), 0 (--offset zero), or the median of
q_target - sign * q_g1 over the paired frames (--offset fit).

  python scripts/fit_joint_map.py --source-info configs/robots/g1_model_12_dex.json \
      --target-info configs/robots/h2.json --source-mjcf g1.xml --target-mjcf h2.xml \
      [--target-pose configs/retarget/h2.yaml] [--source-csv dir --target-csv dir] \
      [--pairs pairs.yaml] [--offset pose|zero|fit] \
      [--suggest] --out configs/mapping/g1_to_h2.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml


def pose_axes(mjcf: str, pose: dict | None = None) -> dict[str, np.ndarray]:
    """World-frame hinge axes with the root at the origin and the joints at `pose` (else 0)."""
    import xml.etree.ElementTree as ET

    import mujoco

    # only the kinematic tree matters here: drop meshes so missing mesh files do not stop loading
    root = ET.parse(mjcf).getroot()
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "mesh" or (child.tag == "geom" and "mesh" in child.attrib):
                parent.remove(child)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    if model.njnt and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
        data.qpos[3] = 1.0  # identity root quaternion
    for name, value in (pose or {}).items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            raise KeyError(f"calibration pose: {name} is not a joint of {mjcf}")
        data.qpos[model.jnt_qposadr[j]] = float(value)
    mujoco.mj_kinematics(model, data)
    axes = {}
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            axes[model.joint(j).name] = data.xaxis[j].copy()
    return axes


def load_pairs_csv(src_dir: str, tgt_dir: str) -> tuple[dict, dict]:
    """Concatenate the joint columns (radians) of all clips present in both directories."""
    import pandas as pd

    src, tgt = {}, {}
    for root, _, files in os.walk(src_dir):
        for f in sorted(files):
            if not f.endswith(".csv"):
                continue
            rel = os.path.relpath(os.path.join(root, f), src_dir)
            if not os.path.exists(os.path.join(tgt_dir, rel)):
                continue
            a = pd.read_csv(os.path.join(root, f))
            b = pd.read_csv(os.path.join(tgt_dir, rel))
            T = min(len(a), len(b))
            for d, df in ((src, a), (tgt, b)):
                for c in df.columns[7:]:
                    name = c[:-4] if c.endswith("_dof") else c
                    d.setdefault(name, []).append(np.deg2rad(df[c].to_numpy()[:T]))
    return ({k: np.concatenate(v) for k, v in src.items()},
            {k: np.concatenate(v) for k, v in tgt.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source-info", required=True)
    ap.add_argument("--target-info", required=True)
    ap.add_argument("--source-mjcf", required=True)
    ap.add_argument("--target-mjcf", required=True)
    ap.add_argument("--source-csv")
    ap.add_argument("--target-csv")
    ap.add_argument("--target-pose", help="retarget spec whose zero_pose is the target's "
                    "calibration pose (configs/retarget/<name>.yaml)")
    ap.add_argument("--pairs")
    ap.add_argument("--offset", choices=["pose", "zero", "fit"], default="pose")
    ap.add_argument("--suggest", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src_info = json.loads(Path(args.source_info).read_text())
    tgt_info = json.loads(Path(args.target_info).read_text())
    src_names, tgt_names = src_info["joint_names"], tgt_info["joint_names"]
    if args.pairs:
        pairs = yaml.safe_load(Path(args.pairs).read_text())
    else:
        pairs = {n: (n if n in tgt_names else None) for n in src_names}

    pose = {}
    if args.target_pose:
        pose = (yaml.safe_load(Path(args.target_pose).read_text()) or {}).get("zero_pose") or {}
    ax_s, ax_t = pose_axes(args.source_mjcf), pose_axes(args.target_mjcf, pose)
    have_data = bool(args.source_csv and args.target_csv)
    if have_data:
        qs, qt = load_pairs_csv(args.source_csv, args.target_csv)
        print(f"paired frames: {len(next(iter(qs.values()))) if qs else 0}")

    joints, problems = {}, []
    print(f"{'G1 joint':28s} {'target':28s} {'axis dot':>8s} {'fit sign':>8s} {'corr':>6s} "
          f"{'offset':>7s} {'resid':>6s}")
    for n in src_names:
        t = pairs.get(n)
        if t is None:
            joints[n] = {"target": None, "sign": 1, "offset": 0.0}
            print(f"{n:28s} {'-':28s}")
            continue
        if t not in tgt_names:
            raise KeyError(f"{t} is not a joint of the target robot")
        dot = float(np.dot(ax_s[n], ax_t[t]))
        sign = 1 if dot > 0 else -1
        line = f"{n:28s} {t:28s} {dot:8.3f}"
        offset = round(float(pose.get(t, 0.0)), 3) if args.offset == "pose" else 0.0
        if abs(abs(dot) - 1) > 0.05:
            problems.append(f"{n} -> {t}: calibration-pose axes are not parallel (dot {dot:.3f})")
        if have_data and n in qs and t in qt:
            x, y = qs[n], qt[t]
            c = float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-6 and y.std() > 1e-6 else 0.0
            fsign = 1 if c >= 0 else -1
            off = float(np.median(y - fsign * x))
            resid = float(np.sqrt(np.mean((y - fsign * x - off) ** 2)))
            line += f" {fsign:8d} {c:6.2f} {off:7.3f} {resid:6.3f}"
            if fsign != sign and abs(c) > 0.3:
                problems.append(f"{n} -> {t}: axis sign {sign} but data sign {fsign} (corr {c:.2f})")
            if args.offset == "fit":
                offset = round(off, 3)
            elif args.offset == "pose" and abs(off - offset) > 0.25:
                problems.append(f"{n} -> {t}: calibration offset {offset:.3f} but data offset "
                                f"{off:.3f}")
        print(line)
        joints[n] = {"target": t, "sign": sign, "offset": offset}

    if have_data and args.suggest:
        print("\nbest-correlated target joint per G1 joint:")
        for n in src_names:
            if n not in qs:
                continue
            best = max(((abs(np.corrcoef(qs[n], qt[t])[0, 1]), t) for t in qt
                        if qt[t].std() > 1e-6 and qs[n].std() > 1e-6), default=(0.0, "-"))
            print(f"  {n:28s} {best[1]:28s} |corr| {best[0]:.2f}")

    unmapped_t = [t for t in tgt_names if t not in {v["target"] for v in joints.values()}]
    out = {
        "source": src_info["robot"],
        "target": tgt_info["robot"],
        "note": (f"drafted by scripts/fit_joint_map.py: sign from the joint axes with the target in "
                 f"its calibration pose {pose or '(all zero)'}, offset {args.offset}; target joints "
                 f"without a G1 joint: {unmapped_t}"),
        "joints": joints,
    }
    Path(args.out).write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"\nwrote {args.out}; target joints left to their default pose: {unmapped_t}")
    for p in problems:
        print("CHECK:", p)


if __name__ == "__main__":
    main()
