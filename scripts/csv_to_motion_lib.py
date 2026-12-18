#!/usr/bin/env python3
"""Convert retargeted robot motion CSVs (BONES-SEED / SOMA Retargeter format) into SONIC
motion-library PKLs for any robot. SONIC's own converter
(gear_sonic/data_process/convert_soma_csv_to_motion_lib.py) hard-codes the G1 joint axes; this one
reads the body tree and joint axes from the robot's MJCF -- the same file the motion library loads
(motion_lib_cfg.asset.assetFileName) -- and matches CSV columns to joints by name. On G1 it
reproduces SONIC's converter exactly (checked with --compare).

CSV columns: Frame, root_translate{X,Y,Z} [cm], root_rotate{X,Y,Z} [deg, scipy "xyz"], then one
column per revolute joint [deg], named <joint> or <joint>_dof.
PKL (one per clip, {clip: entry}): root_trans_offset (T,3) [m], pose_aa (T,bodies,3) axis-angle
per MJCF body (root first), dof (T,joints) in MJCF joint order, root_rot (T,4) xyzw,
smpl_joints (T,24,3) zeros, fps.

  python scripts/csv_to_motion_lib.py --mjcf robot.xml --input csv_dir --output out_dir \
      --fps 30 --fps_source 120 [--workers 16] [--compare reference_pkl_dir]
The input may hold CSVs directly or in session sub-folders; the output keeps the sub-folders.
"""

from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import joblib
import numpy as np
from scipy.spatial import transform


def parse_mjcf(path: str):
    """Bodies in the motion library's depth-first order and hinge joints in MJCF document order,
    following gear_sonic.utils.motion_lib.torch_humanoid_batch.Humanoid_Batch."""
    world = ET.parse(path).getroot().find("worldbody")
    bodies: list[str] = []
    joints: list[tuple[str, np.ndarray, int]] = []  # (name, axis, body index)

    def visit(node):
        b = len(bodies)
        bodies.append(node.get("name"))
        own = node.findall("joint")
        if len(own) == 6:  # root built from 6 single-axis joints (Humanoid_Batch skips them)
            own = []
        hinges = [j for j in own if j.get("type", "hinge") != "free"]
        if len(hinges) > 1:
            raise ValueError(f"body {bodies[b]} has {len(hinges)} joints; the motion library "
                             "supports one hinge per body")
        for j in hinges:
            if j.get("type", "hinge") != "hinge":
                raise ValueError(f"joint {j.get('name')}: type {j.get('type')} is not supported")
            if j.get("axis") is None:  # MuJoCo's default, but Humanoid_Batch needs it spelled out
                raise ValueError(f"joint {j.get('name')}: no axis attribute (SONIC's motion library "
                                 "reads it explicitly; write axis=\"0 0 1\")")
            axis = np.array([float(a) for a in j.get("axis").split()], dtype=np.float32)
            joints.append((j.get("name"), axis, b))
        for child in node.findall("body"):
            visit(child)

    visit(world.find("body"))

    # Humanoid_Batch reads the axes in document order but extracts joint angles in body order:
    # they must agree.
    doc = [j.get("name") for j in world.iter("joint") if j.get("type", "hinge") != "free"]
    if len(doc) == len(joints) + 6:
        doc = doc[6:]
    if doc != [n for n, _, _ in joints]:
        raise ValueError("joint document order differs from body order; reorder the MJCF")
    for name, axis, _ in joints:
        nz = np.flatnonzero(axis)
        if len(nz) != 1 or abs(axis[nz[0]]) != 1.0:
            raise ValueError(f"joint {name}: axis {axis} must be a unit x, y or z axis")
        if axis[nz[0]] < 0:
            raise ValueError(f"joint {name}: negative axis {axis}; the motion library sums the "
                             "axis-angle components to get joint angles, so flip the axis (and "
                             "the joint's sign convention) or patch Humanoid_Batch first")
    return bodies, joints


def load_csv(csv_path: str, joint_names: list[str]):
    import pandas as pd

    data = pd.read_csv(csv_path)
    root_pos = data[["root_translateX", "root_translateY", "root_translateZ"]].to_numpy(
        np.float32) / 100.0
    euler = data[["root_rotateX", "root_rotateY", "root_rotateZ"]].to_numpy(np.float64)
    root_quat_xyzw = transform.Rotation.from_euler("xyz", euler, degrees=True).as_quat().astype(
        np.float32)
    cols = set(data.columns)
    picked = []
    for n in joint_names:
        c = n if n in cols else f"{n}_dof"
        if c not in cols:
            raise KeyError(f"{os.path.basename(csv_path)}: no column for joint {n}")
        picked.append(c)
    dof = np.deg2rad(data[picked].to_numpy(np.float64)).astype(np.float32)
    return root_pos, root_quat_xyzw, dof


def convert(root_pos, root_quat_xyzw, dof, joints, n_bodies, fps):
    T = len(root_pos)
    pose_aa = np.zeros((T, n_bodies, 3), dtype=np.float32)
    pose_aa[:, 0] = transform.Rotation.from_quat(root_quat_xyzw).as_rotvec()
    for k, (_, axis, b) in enumerate(joints):
        pose_aa[:, b] = axis[None] * dof[:, k:k + 1]
    return {
        "root_trans_offset": root_pos.astype(np.float32),
        "pose_aa": pose_aa,
        "dof": dof.astype(np.float32),
        "root_rot": root_quat_xyzw.astype(np.float32),
        "smpl_joints": np.zeros((T, 24, 3), dtype=np.float32),
        "fps": fps,
    }


def downsample(entry: dict, fps_source: int, fps_target: int) -> dict:
    jump = int(fps_source / fps_target)
    if fps_source == fps_target or jump <= 1:
        return entry
    out = {k: v[::jump] for k, v in entry.items() if k != "fps"}
    out["fps"] = fps_target
    return out


def _job(args):
    csv_path, out_path, joints, n_bodies, fps, fps_source = args
    name = os.path.splitext(os.path.basename(csv_path))[0]
    try:
        pos, quat, dof = load_csv(csv_path, [n for n, _, _ in joints])
        entry = convert(pos, quat, dof, joints, n_bodies, fps_source or fps)
        if fps_source:
            entry = downsample(entry, fps_source, fps)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        joblib.dump({name: entry}, out_path, compress=True)
        return None
    except Exception as e:  # noqa: BLE001
        return f"{csv_path}: {e}"


def compare(out_dir: str, ref_dir: str) -> int:
    """Compare every PKL under out_dir with the PKL of the same relative path under ref_dir."""
    bad = n = 0
    for root, _, files in os.walk(out_dir):
        for f in files:
            if not f.endswith(".pkl"):
                continue
            rel = os.path.relpath(os.path.join(root, f), out_dir)
            ref_path = os.path.join(ref_dir, rel)
            if not os.path.exists(ref_path):
                print(f"missing in reference: {rel}")
                bad += 1
                continue
            a, b = joblib.load(os.path.join(root, f)), joblib.load(ref_path)
            (ka, ea), (kb, eb) = next(iter(a.items())), next(iter(b.items()))
            ok = ka == kb and ea["fps"] == eb["fps"]
            for key in ("root_trans_offset", "pose_aa", "dof", "root_rot", "smpl_joints"):
                ok &= ea[key].shape == eb[key].shape and np.allclose(ea[key], eb[key], atol=1e-5)
            n += 1
            if not ok:
                bad += 1
                print(f"differs: {rel}")
    print(f"compared {n} files, {bad} differ or are missing")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--fps_source", type=int, default=120)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--compare", default=None, help="reference PKL dir to compare against")
    args = ap.parse_args()

    bodies, joints = parse_mjcf(args.mjcf)
    print(f"{os.path.basename(args.mjcf)}: {len(bodies)} bodies, {len(joints)} joints")
    jobs = []
    for root, _, files in os.walk(args.input, followlinks=True):
        for f in sorted(files):
            if f.endswith(".csv"):
                rel = os.path.relpath(os.path.join(root, f), args.input)
                out = os.path.join(args.output, os.path.splitext(rel)[0] + ".pkl")
                jobs.append((os.path.join(root, f), out, joints, len(bodies), args.fps,
                             args.fps_source))
    with Pool(args.workers) as pool:
        errors = [e for e in pool.imap_unordered(_job, jobs, chunksize=8) if e]
    print(f"converted {len(jobs) - len(errors)}/{len(jobs)} CSV files")
    for e in errors[:20]:
        print("  failed:", e)
    bad = compare(args.output, args.compare) if args.compare else 0
    return 1 if errors or bad else 0


if __name__ == "__main__":
    sys.exit(main())
