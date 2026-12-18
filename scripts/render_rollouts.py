#!/usr/bin/env python3
"""Render recorded evaluation clips (scripts/record_rollouts.sh) as videos with MuJoCo (EGL).

Each video shows the robot as simulated by the policy (solid) and the reference motion it tracks
(translucent blue) in one scene, with the camera following the robot. The reference is drawn at the
robot's horizontal position, so the two poses can be compared directly (the root-relative error
that MPJPE-L measures); its true distance from the robot (global drift) is printed in the caption,
with the run, the clip and the time. When the episode ended early (tracking lost) the last frame is
held for a second with a red note.

  MUJOCO_GL=egl python scripts/render_rollouts.py --mjcf <robot.xml> --label <run> --out <dir> \
      <clip.npz> [<clip.npz> ...] [--jobs 8]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import pathlib

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render_motion import load_model

GHOST = np.array([0.25, 0.55, 1.0, 0.35], dtype=np.float32)
INK, RED = (255, 255, 255), (255, 90, 90)  # drawn with a dark outline: readable on sky and floor


def joint_index(model: mujoco.MjModel, recorded: list[str]) -> np.ndarray:
    """Positions in the recorded (Isaac Lab) joint order of the MJCF's hinge joints."""
    hinge = [model.joint(j).name for j in range(model.njnt)
             if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or model.nq != 7 + len(hinge):
        raise ValueError("the MJCF needs a free root joint followed by hinge joints only")
    missing = [h for h in hinge if h not in recorded]
    if missing:
        raise ValueError(f"joints in the MJCF but not recorded: {missing}")
    return np.array([recorded.index(h) for h in hinge])


def set_pose(model, data, idx, pos, quat_wxyz, joints) -> None:
    data.qpos[:3] = pos
    data.qpos[3:7] = quat_wxyz
    data.qpos[7:] = joints[idx]
    mujoco.mj_kinematics(model, data)


def font(size: int):
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def caption(img: np.ndarray, lines, fnt) -> np.ndarray:
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    y = 6
    for text, color in lines:
        draw.text((10, y), text, fill=color, font=fnt, stroke_width=2, stroke_fill=(0, 0, 0))
        y += fnt.size + 5 if hasattr(fnt, "size") else 16
    return np.asarray(im)


def render_clip(task) -> tuple[str, int, bool]:
    npz, mjcf, label, out_dir, (width, height) = task
    z = np.load(npz)
    model = load_model(mjcf)
    idx = joint_index(model, [str(n) for n in z["joint_names"]])
    robot, ref = mujoco.MjData(model), mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height, width)
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = 135.0, -15.0
    stand = float(np.median(z["ref_root_pos"][:, 2]))
    cam.distance = 1.2 + 2.6 * stand
    dt, steps = float(z["dt"]), len(z["robot_root_pos"])
    lost, clip = bool(z["tracking_lost"]), str(z["clip"])
    fnt = font(15)
    path = pathlib.Path(out_dir) / (pathlib.Path(npz).stem + ".mp4")
    fps = int(round(1.0 / dt))
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8) as w:
        frame = None
        for t in range(steps):
            set_pose(model, robot, idx, z["robot_root_pos"][t], z["robot_root_quat"][t],
                     z["robot_joint_pos"][t])
            ref_pos = np.array(z["ref_root_pos"][t], dtype=float)
            drift = float(np.linalg.norm(ref_pos[:2] - z["robot_root_pos"][t][:2]))
            ref_pos[:2] = z["robot_root_pos"][t][:2]  # same place as the robot: compare the poses
            set_pose(model, ref, idx, ref_pos, z["ref_root_quat"][t], z["ref_joint_pos"][t])
            cam.lookat[:] = [robot.qpos[0], robot.qpos[1], 0.6 * stand]
            renderer.update_scene(robot, cam)
            scene = renderer.scene
            first = scene.ngeom
            mujoco.mjv_addGeoms(model, ref, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            for g in range(first, scene.ngeom):
                scene.geoms[g].rgba[:] = GHOST
            lines = [(f"{label}   {clip}", INK),
                     (f"t = {t * dt:5.2f} s   global drift {drift:.2f} m", INK),
                     ("solid: policy   blue: reference, at the robot's position", INK)]
            frame = caption(renderer.render(), lines, fnt)
            w.append_data(frame)
        if lost and frame is not None:
            img = renderer.render()
            held = caption(img, lines + [(f"tracking lost at t = {(steps - 1) * dt:.2f} s", RED)], fnt)
            for _ in range(fps):
                w.append_data(held)
    renderer.close()
    return str(path), steps, lost


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("clips", nargs="+", help="recorded clips (.npz)")
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--label", required=True, help="run name shown in the caption")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [(c, args.mjcf, args.label, str(args.out), (args.width, args.height)) for c in args.clips]
    with mp.get_context("spawn").Pool(min(args.jobs, len(tasks))) as pool:
        for path, steps, lost in pool.imap_unordered(render_clip, tasks):
            print(f"wrote {path}: {steps} steps" + ("  (tracking lost)" if lost else ""), flush=True)


if __name__ == "__main__":
    main()
