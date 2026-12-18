#!/usr/bin/env python3
"""Re-root a URDF at another link by reversing the joints between the old root and the new one.

SONIC's anchor (body 0 of the articulation) is the pelvis on G1 and H2. Sprout's URDF is rooted at
torso_link, with pelvis_link hanging below it through waist_yaw_joint, so the URDF is re-rooted at
the pelvis to give the pretrained policy the same anchor.

A moving joint can be reversed exactly, without moving any link frame, only when its origin has no
rotation and its offset lies along its axis (true for Sprout's waist yaw joint: the pelvis sits
0.2 mm below the torso on the yaw axis). The reversed joint keeps its axis, gets the opposite
offset, and its angle changes sign (q_new = -q_old: limits negated and swapped); on the real robot
the command for that joint is therefore -q. Fixed joints are inverted in full. Anything else is
refused.

  python scripts/reroot_urdf.py <in.urdf> <new root link> <out.urdf>
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET

import numpy as np


def vec(text: str | None) -> np.ndarray:
    return np.array([float(v) for v in (text or "0 0 0").split()])


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def matrix_rpy(m: np.ndarray) -> np.ndarray:
    p = np.arcsin(-np.clip(m[2, 0], -1.0, 1.0))
    if abs(np.cos(p)) > 1e-9:
        r, y = np.arctan2(m[2, 1], m[2, 2]), np.arctan2(m[1, 0], m[0, 0])
    else:  # gimbal lock: put everything in yaw
        r, y = 0.0, np.arctan2(-m[0, 1], m[1, 1])
    return np.array([r, p, y])


def fmt(v: np.ndarray) -> str:
    return " ".join(f"{x:.9g}" for x in v)


def reverse(joint: ET.Element) -> None:
    parent, child = joint.find("parent"), joint.find("child")
    pl, cl = parent.get("link"), child.get("link")
    parent.set("link", cl)
    child.set("link", pl)
    origin = joint.find("origin")
    if origin is None:
        origin = ET.SubElement(joint, "origin")
    xyz, rpy = vec(origin.get("xyz")), vec(origin.get("rpy"))
    name, kind = joint.get("name"), joint.get("type")
    if kind == "fixed":
        rot = rpy_matrix(rpy)
        origin.set("xyz", fmt(-rot.T @ xyz))
        origin.set("rpy", fmt(matrix_rpy(rot.T)))
        return
    if kind not in ("revolute", "continuous"):
        raise ValueError(f"{name}: cannot reverse a {kind} joint")
    axis = vec(joint.find("axis").get("xyz") if joint.find("axis") is not None else "1 0 0")
    axis = axis / np.linalg.norm(axis)
    off_axis = xyz - (xyz @ axis) * axis
    if np.abs(rpy).max() > 1e-9 or np.linalg.norm(off_axis) > 1e-6:
        raise ValueError(f"{name}: origin rpy {rpy} / offset {xyz} off the axis {axis}; "
                         "reversing it would move link frames")
    origin.set("xyz", fmt(-xyz))
    origin.set("rpy", "0 0 0")
    limit = joint.find("limit")
    if limit is not None and limit.get("lower") is not None and limit.get("upper") is not None:
        lo, hi = float(limit.get("lower")), float(limit.get("upper"))
        limit.set("lower", f"{-hi:.9g}")
        limit.set("upper", f"{-lo:.9g}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("urdf")
    ap.add_argument("root")
    ap.add_argument("out")
    args = ap.parse_args()
    tree = ET.parse(args.urdf)
    robot = tree.getroot()
    by_child = {j.find("child").get("link"): j for j in robot.findall("joint")}
    links = [l.get("name") for l in robot.findall("link")]
    if args.root not in links:
        raise KeyError(f"{args.root} is not a link of {args.urdf}")
    old_root = next(l for l in links if l not in by_child)
    path, link = [], args.root
    while link != old_root:  # joints from the new root up to the old one
        path.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    for joint in path:
        reverse(joint)
        if joint.get("type") != "fixed":
            joint.append(ET.Comment(f" reversed by reroot_urdf.py: angle is minus the original "
                                    f"{joint.get('name')} (root moved from {old_root}) "))
    ET.indent(tree, space="  ")
    tree.write(args.out, encoding="utf-8", xml_declaration=True)
    print(f"{args.out}: root {old_root} -> {args.root}; reversed {[j.get('name') for j in path]}")


if __name__ == "__main__":
    main()
