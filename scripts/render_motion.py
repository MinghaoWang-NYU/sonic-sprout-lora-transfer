#!/usr/bin/env python3
"""Render reference motions from SONIC motion-library PKLs with MuJoCo (offscreen, EGL), one robot
or several side by side, to check retargeting by eye (e.g. G1 from BONES-SEED next to the same
human clip retargeted to a new robot).

  MUJOCO_GL=egl python scripts/render_motion.py --out clip.mp4 \
      --robot g1.xml:motion_lib_g1/loco_test/220721/clip.pkl \
      --robot h2.xml:motion_lib_h2/loco_test/220721/clip.pkl  [--seconds 8] [--fps 30]

Each --robot is <MJCF>:<PKL>. The PKL holds {clip: {root_trans_offset, root_rot (xyzw), dof, fps}}
with dof in the MJCF's joint order (what scripts/csv_to_motion_lib.py writes). A floor and a light
are added; the camera follows each robot's root from the side.
"""

from __future__ import annotations

import argparse
import pathlib
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import joblib
import mujoco
import numpy as np


def load_model(mjcf: str) -> mujoco.MjModel:
    root = ET.parse(mjcf).getroot()
    base = pathlib.Path(mjcf).resolve().parent
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    comp.set("meshdir", str(base / comp.get("meshdir", "")))  # absolute, since we load from a string
    world = root.find("worldbody")
    if not any(g.get("type") == "plane" for g in world.findall("geom")):  # keep the model's own floor
        ET.SubElement(world, "geom", {"name": "p3_floor", "type": "plane", "size": "0 0 0.05",
                                      "rgba": "0.85 0.85 0.85 1", "contype": "0", "conaffinity": "0"})
    ET.SubElement(world, "light", {"pos": "0 0 4", "dir": "0 0 -1", "directional": "true"})
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    glob = vis.find("global")
    if glob is None:
        glob = ET.SubElement(vis, "global")
    glob.set("offwidth", "1920")
    glob.set("offheight", "1080")
    head = vis.find("headlight")
    if head is None:
        head = ET.SubElement(vis, "headlight")
    head.set("ambient", "0.45 0.45 0.45")
    head.set("diffuse", "0.6 0.6 0.6")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def frames(model, motion, size, n, fps_out):
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = 90.0, -12.0
    # frame robots of different size alike: distance grows with the standing root height
    cam.distance = 1.2 + 2.6 * float(np.median(motion["root_trans_offset"][:, 2]))
    fps_in = float(motion["fps"])
    T = len(motion["dof"])
    out = []
    for k in range(n):
        t = min(int(round(k * fps_in / fps_out)), T - 1)
        x, y, z, w = motion["root_rot"][t]
        data.qpos[:3] = motion["root_trans_offset"][t]
        data.qpos[3:7] = [w, x, y, z]
        data.qpos[7:7 + motion["dof"].shape[1]] = motion["dof"][t]
        mujoco.mj_kinematics(model, data)
        cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.6 * data.qpos[2]]
        renderer.update_scene(data, cam)
        out.append(renderer.render())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--robot", action="append", required=True, help="<MJCF>:<PKL>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    panels = []
    for spec in args.robot:
        mjcf, pkl = spec.rsplit(":", 1)
        motion = next(iter(joblib.load(pkl).values()))
        model = load_model(mjcf)
        nq_dof = model.nq - 7
        if motion["dof"].shape[1] != nq_dof:
            raise ValueError(f"{pkl}: {motion['dof'].shape[1]} joints, {mjcf} has {nq_dof}")
        dur = len(motion["dof"]) / float(motion["fps"])
        n = int(min(args.seconds, dur) * args.fps)
        panels.append(frames(model, motion, (args.width, args.height), n, args.fps))
    n = min(len(p) for p in panels)
    with imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=7,
                            macro_block_size=8) as w:
        for k in range(n):
            w.append_data(np.concatenate([p[k] for p in panels], axis=1))
    print(f"wrote {args.out}: {n} frames, {len(panels)} panel(s)")


if __name__ == "__main__":
    main()
