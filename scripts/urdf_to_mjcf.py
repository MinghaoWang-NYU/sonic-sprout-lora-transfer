#!/usr/bin/env python3
"""Make the motion-library MJCF of a robot from its URDF with MuJoCo, when the lab provides only a
URDF. SONIC's motion library (Humanoid_Batch) needs: a free joint on the root body, one hinge per
moving body (fixed links fused into their parent, as Isaac Lab does), and one actuator per hinge.

  python scripts/urdf_to_mjcf.py robot.urdf out.xml [--mesh-dir meshes] [--root pelvis]

Checks after writing: joint and body sets equal the URDF's movable joints and merged links, and
every hinge axis is +x, +y or +z (what the motion library assumes; see csv_to_motion_lib.py).
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from csv_to_motion_lib import parse_mjcf  # noqa: E402
from make_robot_module import urdf_order  # noqa: E402


def _vec(e, key, default):
    return np.array([float(v) for v in e.get(key, default).split()])


def flatten_frames(root: ET.Element) -> int:
    """Move the children of every <frame> into the frame's parent, folding the frame's pose into
    theirs. MuJoCo writes fused static links (fixed URDF joints) as frames, but SONIC's mesh loader
    expects every mesh geom to sit directly in a named body."""
    n = 0
    while True:
        hit = next(((par, f) for par in root.iter() for f in list(par) if f.tag == "frame"), None)
        if hit is None:
            return n
        par, frame = hit
        fp, fq = _vec(frame, "pos", "0 0 0"), _vec(frame, "quat", "1 0 0 0")
        if set(frame.attrib) - {"name", "pos", "quat"}:
            raise ValueError(f"frame with unsupported attributes {frame.attrib}")
        at = list(par).index(frame)
        for k, child in enumerate(list(frame)):
            if "fromto" in child.attrib:
                a, b = np.split(_vec(child, "fromto", ""), 2)
                ra, rb = np.zeros(3), np.zeros(3)
                mujoco.mju_rotVecQuat(ra, a, fq)
                mujoco.mju_rotVecQuat(rb, b, fq)
                child.set("fromto", " ".join(f"{v:.9g}" for v in np.concatenate([ra + fp, rb + fp])))
            else:
                if set(child.attrib) & {"euler", "axisangle", "xyaxes", "zaxis"}:
                    raise ValueError(f"{child.tag} in a frame uses an orientation other than quat")
                cp, cq = _vec(child, "pos", "0 0 0"), _vec(child, "quat", "1 0 0 0")
                rp, q = np.zeros(3), np.zeros(4)
                mujoco.mju_rotVecQuat(rp, cp, fq)
                mujoco.mju_mulQuat(q, fq, cq)
                child.set("pos", " ".join(f"{v:.9g}" for v in rp + fp))
                child.set("quat", " ".join(f"{v:.9g}" for v in q))
            par.insert(at + k, child)
        par.remove(frame)
        n += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("urdf", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--mesh-dir", default=None, help="mesh folder relative to the URDF (default: as in the URDF)")
    args = ap.parse_args()

    text = args.urdf.read_text()
    root = ET.fromstring(text)
    # The articulation root must be a moving body: drop a dummy world link attached by a fixed
    # joint, then hang the real root on a floating joint below a new dummy link (MuJoCo makes that
    # a free joint; with fusestatic a jointless root would be fused into the world).
    joints = root.findall("joint")
    children = {j.find("child").get("link") for j in joints}
    roots = [l.get("name") for l in root.findall("link") if l.get("name") not in children]
    if len(roots) != 1:
        raise ValueError(f"expected one root link, got {roots}")
    top = roots[0]
    out_of_top = [j for j in joints if j.find("parent").get("link") == top]
    if root.find(f"link[@name='{top}']/inertial") is None and len(out_of_top) == 1 \
            and out_of_top[0].get("type") in ("fixed", "floating"):
        root.remove(root.find(f"link[@name='{top}']"))
        root.remove(out_of_top[0])
        top = out_of_top[0].find("child").get("link")
    ET.SubElement(root, "link", {"name": "p3_world"})
    fj = ET.SubElement(root, "joint", {"name": "floating_base_joint", "type": "floating"})
    ET.SubElement(fj, "parent", {"link": "p3_world"})
    ET.SubElement(fj, "child", {"link": top})
    # MuJoCo reads a <mujoco><compiler .../></mujoco> block inside a URDF
    for old in root.findall("mujoco"):
        root.remove(old)
    mj = ET.SubElement(root, "mujoco")
    comp = ET.SubElement(mj, "compiler", {"fusestatic": "true", "discardvisual": "false",
                                           "balanceinertia": "true", "strippath": "false"})
    if args.mesh_dir:
        comp.set("meshdir", args.mesh_dir)
    tmp = args.urdf.with_suffix(".mjimport.urdf")
    tmp.write_text(ET.tostring(root, encoding="unicode"))
    try:
        model = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink(missing_ok=True)
    raw = args.out.with_suffix(".raw.xml")
    mujoco.mj_saveLastXML(str(raw), model)
    xml = raw.read_text()
    raw.unlink()

    tree = ET.fromstring(xml)
    flatten_frames(tree)
    world = tree.find("worldbody")
    base = world.find("body")
    if base is None:
        raise RuntimeError("no body under worldbody")
    if base.find("freejoint") is None and not any(j.get("type") == "free" for j in base.findall("joint")):
        base.insert(0, ET.Element("freejoint", {"name": "floating_base_joint"}))
    hinges = [j.get("name") for j in world.iter("joint") if j.get("type", "hinge") == "hinge"]
    # MuJoCo leaves out default values when it saves (axis "0 0 1"), but SONIC's motion library
    # reads every hinge's axis attribute: write them all out
    for j in world.iter("joint"):
        if j.get("type", "hinge") == "hinge" and j.get("axis") is None:
            j.set("axis", "0 0 1")
    act = tree.find("actuator")
    if act is None:
        act = ET.SubElement(tree, "actuator")
    have = {m.get("joint") for m in act}
    for name in hinges:
        if name not in have:
            ET.SubElement(act, "motor", {"name": name, "joint": name})
    ET.indent(tree)
    args.out.write_text(ET.tostring(tree, encoding="unicode"))

    # checks against the URDF (Isaac Lab view) and the motion library's parser
    il_bodies, il_joints = urdf_order(str(args.urdf))
    bodies, joints = parse_mjcf(str(args.out))  # raises on non +x/+y/+z axes
    names = [n for n, _, _ in joints]
    if sorted(names) != sorted(j["name"] for j in il_joints):
        raise RuntimeError(f"joints differ from the URDF: {set(names) ^ {j['name'] for j in il_joints}}")
    if sorted(bodies) != sorted(il_bodies):
        raise RuntimeError(f"bodies differ from the merged URDF: {set(bodies) ^ set(il_bodies)}")
    print(f"wrote {args.out}: {len(bodies)} bodies, {len(joints)} hinges, root {bodies[0]}")


if __name__ == "__main__":
    main()
