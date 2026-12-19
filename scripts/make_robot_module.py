#!/usr/bin/env python3
"""Write a SONIC robot module (sonic_patches/robots/<name>.py) for a new robot from its URDF and
MJCF, following the new-embodiment guide (user_guide/new_embodiments.html) and the shipped
gear_sonic/envs/manager_env/robots/h2.py:

- Isaac Lab order: bodies and joints breadth-first over the URDF tree with fixed joints merged and
  each link's children sorted by name, which reproduces the shipped G1 and H2 lists (--check) and
  the order Isaac Lab gives Sprout (file order does not: in Sprout's re-rooted URDF the waist joint
  comes before the hips and the neck before the shoulders);
- MuJoCo order: bodies depth-first and hinge joints in document order of the MJCF (the motion
  library's order); the index arrays convert between the two;
- PD gains from armature, natural frequency and damping ratio (stiffness = armature * w^2,
  damping = 2 * zeta * armature * w) unless the spec gives them; action scale = 0.25 * effort /
  stiffness unless the spec gives one;
- the URDF (+ meshes) and MJCF (+ meshes) are copied to sonic_patches/assets/ for apply.py.

  python scripts/make_robot_module.py configs/robots/<name>_module.yaml [--check gear_sonic module]

Spec (YAML):
  name: sprout                  # SONIC robot type; module and constant names derive from it
  urdf: /abs/path/robot.urdf
  mjcf: /abs/path/robot.xml     # same joint and body names as the URDF
  mesh_dirs: [/abs/path/meshes] # extra folders searched for mesh files
  init_height: 0.65             # pelvis height of the standing pose [m]
  default_pose: {regex: rad}    # standing pose (Isaac Lab init_state.joint_pos)
  natural_freq_hz: 10.0
  damping_ratio: 2.0
  armature: {regex: kg m^2}     # first matching regex wins; falls back to the MJCF joint armature
  stiffness: {regex: N m/rad}   # optional; joints without a match: armature * w^2
  damping: {regex: N m s/rad}   # optional; joints without a match: 2 * zeta * armature * w
  effort: {regex: N m}          # falls back to the URDF <limit effort>
  velocity: {regex: rad/s}      # falls back to the URDF <limit velocity>
  action_scale: {regex: rad}    # optional; joints without a match: 0.25 * effort / stiffness
  vr_3points_bodies: [torso_link, left_wrist_link, right_wrist_link]
  foot_bodies: [left_foot_link, right_foot_link]
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from csv_to_motion_lib import parse_mjcf  # noqa: E402


def urdf_order(urdf: str):
    """Isaac Lab body and joint order: breadth-first over movable joints, fixed joints merged,
    children sorted by link name."""
    root_el = ET.parse(urdf).getroot()
    joints = []
    for j in root_el.findall("joint"):
        lim = j.find("limit")
        joints.append({
            "name": j.get("name"), "type": j.get("type"),
            "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
            "effort": float(lim.get("effort")) if lim is not None and lim.get("effort") else None,
            "velocity": float(lim.get("velocity")) if lim is not None and lim.get("velocity") else None,
        })
    children = defaultdict(list)
    for j in joints:
        children[j["parent"]].append(j)
    child_links = {j["child"] for j in joints}
    roots = [l.get("name") for l in root_el.findall("link") if l.get("name") not in child_links]
    if len(roots) != 1:
        raise ValueError(f"expected one root link, got {roots}")
    root = roots[0]
    # a dummy world link attached by one fixed/floating joint is not part of the articulation
    if len(children[root]) == 1 and children[root][0]["type"] in ("fixed", "floating") \
            and root_el.find(f"link[@name='{root}']/inertial") is None:
        root = children[root][0]["child"]

    def movable_children(link):
        out = []
        for j in sorted(children[link], key=lambda j: j["child"]):
            if j["type"] == "fixed":
                out.extend(movable_children(j["child"]))
            else:
                out.append(j)
        return out

    bodies, order, level = [root], [], [root]
    while level:
        nxt = []
        for link in level:
            for j in movable_children(link):
                if j["type"] not in ("revolute", "continuous"):
                    raise ValueError(f"joint {j['name']}: type {j['type']} is not supported")
                bodies.append(j["child"])
                order.append(j)
                nxt.append(j["child"])
        level = nxt
    return bodies, order


def first_match(table: dict, name: str):
    for pattern, value in (table or {}).items():
        if re.fullmatch(pattern, name):
            return float(value)
    return None


def mjcf_armature(mjcf: str) -> dict[str, float]:
    """Joint armature from the MJCF (joint attribute or its default class)."""
    root = ET.parse(mjcf).getroot()
    classes = {}
    for d in root.iter("default"):
        j = d.find("joint")
        if d.get("class") and j is not None and j.get("armature"):
            classes[d.get("class")] = float(j.get("armature"))
    top = root.find("default/joint")
    base = float(top.get("armature")) if top is not None and top.get("armature") else None
    out = {}
    for j in root.find("worldbody").iter("joint"):
        if j.get("armature"):
            out[j.get("name")] = float(j.get("armature"))
        elif j.get("class") in classes:
            out[j.get("name")] = classes[j.get("class")]
        elif base is not None:
            out[j.get("name")] = base
    return out


def copy_with_meshes(src: pathlib.Path, dst_dir: pathlib.Path, dst_name: str, roots: list,
                     mesh_sub: str = "meshes") -> None:
    """Copy a URDF/MJCF and every mesh file it names into dst_dir, meshes under dst_dir/mesh_sub
    (a robot-specific folder, so shared asset folders never get files overwritten)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    text = src.read_text()
    meshdir = ""
    is_mjcf = ET.fromstring(text).tag == "mujoco"  # a URDF may carry a <mujoco> compiler hint
    m = re.search(r'meshdir="([^"]*)"', text) if is_mjcf else None
    if m:
        meshdir = m.group(1)
        text = text.replace(m.group(0), f'meshdir="{mesh_sub}/"')
    (dst_dir / mesh_sub).mkdir(exist_ok=True)
    missing = []

    def repl(mm):
        attr, ref = mm.group(1), mm.group(2)
        rel = re.sub(r"^package://[^/]*/", "", ref)
        name = pathlib.Path(rel).name
        for root in [src.parent / meshdir, src.parent] + roots:
            for cand in (root / rel, root / name, root / "meshes" / name):
                if cand.is_file():
                    shutil.copy2(cand, dst_dir / mesh_sub / name)
                    return f'{attr}="{name if meshdir else mesh_sub + "/" + name}"'
        missing.append(ref)
        return mm.group(0)

    text = re.sub(r'(filename|file)="([^"]+\.(?:stl|STL|obj|OBJ|dae|DAE))"', repl, text)
    if missing:
        raise FileNotFoundError(f"{src.name}: meshes not found: {missing[:5]} ({len(missing)} total)")
    (dst_dir / dst_name).write_text(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("spec")
    ap.add_argument("--check", help="shipped SONIC robot module to compare orders with (no files written)")
    args = ap.parse_args()
    spec = yaml.safe_load(pathlib.Path(args.spec).read_text())
    name, up = spec["name"], spec["name"].upper()

    il_bodies, il_joints = urdf_order(spec["urdf"])
    il_dof = [j["name"] for j in il_joints]
    mj_bodies, mj_joints = parse_mjcf(spec["mjcf"])
    mj_dof = [n for n, _, _ in mj_joints]
    if sorted(il_dof) != sorted(mj_dof):
        raise ValueError(f"URDF/MJCF joints differ: {set(il_dof) ^ set(mj_dof)}")
    if sorted(il_bodies) != sorted(mj_bodies):
        raise ValueError(f"URDF (merged)/MJCF bodies differ: {set(il_bodies) ^ set(mj_bodies)}")
    m2i_dof = [mj_dof.index(n) for n in il_dof]
    i2m_dof = [il_dof.index(n) for n in mj_dof]
    m2i_body = [mj_bodies.index(n) for n in il_bodies]
    i2m_body = [il_bodies.index(n) for n in mj_bodies]

    if args.check:
        print("compare with", args.check)
        text = pathlib.Path(args.check).read_text()
        stem = pathlib.Path(args.check).stem.upper()
        ref = re.search(rf"{stem}_ISAACLAB_JOINTS = \[(.*?)\]", text, re.S)
        ref_bodies = re.findall(r'"([^"]+)"', ref.group(1)) if ref else []
        print("Isaac Lab bodies match:", ref_bodies == il_bodies)
        for key, ours in (("MUJOCO_TO_ISAACLAB_DOF", m2i_dof), ("ISAACLAB_TO_MUJOCO_DOF", i2m_dof),
                          ("MUJOCO_TO_ISAACLAB_BODY", m2i_body), ("ISAACLAB_TO_MUJOCO_BODY", i2m_body)):
            mm = re.search(rf"_{key} = \[(.*?)\]", text, re.S)
            vals = [int(v) for v in re.findall(r"-?\d+", mm.group(1))] if mm else None
            print(f"{key} match:", vals == ours)
        return

    # actuators
    arm_mjcf = mjcf_armature(spec["mjcf"])
    w = 2.0 * math.pi * float(spec.get("natural_freq_hz", 10.0))
    zeta = float(spec.get("damping_ratio", 2.0))
    rows = {}
    for j in il_joints:
        n = j["name"]
        arm = first_match(spec.get("armature"), n) or arm_mjcf.get(n)
        eff = first_match(spec.get("effort"), n) or j["effort"]
        vel = first_match(spec.get("velocity"), n) or j["velocity"]
        if not arm or not eff or not vel:
            raise ValueError(f"{n}: need armature/effort/velocity (got {arm}, {eff}, {vel})")
        kp = first_match(spec.get("stiffness"), n)
        kd = first_match(spec.get("damping"), n)
        rows[n] = (arm, arm * w * w if kp is None else kp, 2.0 * zeta * arm * w if kd is None else kd,
                   eff, vel)
    scale_set = {n: v for n in rows if (v := first_match(spec.get("action_scale"), n)) is not None}
    scale = {n: scale_set.get(n, 0.25 * r[3] / r[1]) for n, r in rows.items()}

    def dict_src(i):
        return "{" + ", ".join(f'"{n}": {r[i]!r}' for n, r in rows.items()) + "}"

    pose = spec.get("default_pose") or {}
    lines = [
        f'"""SONIC robot config for {name} (generated by scripts/make_robot_module.py from',
        f'{pathlib.Path(spec["urdf"]).name} and {pathlib.Path(spec["mjcf"]).name}). PD gains: '
        + ("as set in the robot spec" if spec.get("stiffness") or spec.get("damping") else
           f'natural frequency {spec.get("natural_freq_hz", 10.0)} Hz, damping ratio {zeta}') + '."""',
        "",
        "import os",
        "",
        "import isaaclab.sim as sim_utils",
        "from isaaclab.actuators import ImplicitActuatorCfg",
        "from isaaclab.assets.articulation import ArticulationCfg",
        "",
        'ASSET_DIR = "gear_sonic/data/assets"',
        "",
        f"# Isaac Lab body order (SONIC names this list *_ISAACLAB_JOINTS)",
        f"{up}_ISAACLAB_JOINTS = {il_bodies!r}",
        f"{up}_ISAACLAB_DOF_NAMES = {il_dof!r}",
        f"{up}_ISAACLAB_TO_MUJOCO_DOF = {i2m_dof!r}",
        f"{up}_MUJOCO_TO_ISAACLAB_DOF = {m2i_dof!r}",
        f"{up}_ISAACLAB_TO_MUJOCO_BODY = {i2m_body!r}",
        f"{up}_MUJOCO_TO_ISAACLAB_BODY = {m2i_body!r}",
        f"{up}_ISAACLAB_TO_MUJOCO_MAPPING = {{",
        f'    "isaaclab_joints": {up}_ISAACLAB_JOINTS,',
        f'    "isaaclab_to_mujoco_dof": {up}_ISAACLAB_TO_MUJOCO_DOF,',
        f'    "mujoco_to_isaaclab_dof": {up}_MUJOCO_TO_ISAACLAB_DOF,',
        f'    "isaaclab_to_mujoco_body": {up}_ISAACLAB_TO_MUJOCO_BODY,',
        f'    "mujoco_to_isaaclab_body": {up}_MUJOCO_TO_ISAACLAB_BODY,',
        "}",
        "",
        f"{up}_ARMATURE = {dict_src(0)}",
        f"{up}_STIFFNESS = {dict_src(1)}",
        f"{up}_DAMPING = {dict_src(2)}",
        f"{up}_EFFORT = {dict_src(3)}",
        f"{up}_VELOCITY = {dict_src(4)}",
        "",
        f"{up}_CFG = ArticulationCfg(",
        "    spawn=sim_utils.UrdfFileCfg(",
        "        fix_base=False,",
        "        replace_cylinders_with_capsules=True,",
        f'        asset_path=f"{{ASSET_DIR}}/robot_description/urdf/{name}/{name}.urdf",',
        "        # one converted USD reused by every run (converted again only when the URDF changes);",
        "        # without usd_dir Isaac Lab writes a new /tmp/IsaacLab/usd_* folder for every process",
        f'        usd_dir=os.path.join(os.environ.get("P3_DATA", "/tmp/IsaacLab"), "usd", "{name}"),',
        "        activate_contact_sensors=True,",
        "        rigid_props=sim_utils.RigidBodyPropertiesCfg(",
        "            disable_gravity=False, retain_accelerations=False, linear_damping=0.0,",
        "            angular_damping=0.0, max_linear_velocity=1000.0, max_angular_velocity=1000.0,",
        "            max_depenetration_velocity=1.0,",
        "        ),",
        "        articulation_props=sim_utils.ArticulationRootPropertiesCfg(",
        "            enabled_self_collisions=True, solver_position_iteration_count=8,",
        "            solver_velocity_iteration_count=4,",
        "        ),",
        "        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(",
        "            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)",
        "        ),",
        "    ),",
        "    init_state=ArticulationCfg.InitialStateCfg(",
        f"        pos=(0.0, 0.0, {float(spec['init_height'])}),",
        f"        joint_pos={pose!r},",
        '        joint_vel={".*": 0.0},',
        "    ),",
        "    soft_joint_pos_limit_factor=0.9,",
        "    actuators={",
        '        "all": ImplicitActuatorCfg(',
        f"            joint_names_expr=list({up}_STIFFNESS),",
        f"            effort_limit_sim={up}_EFFORT,",
        f"            velocity_limit_sim={up}_VELOCITY,",
        f"            stiffness={up}_STIFFNESS,",
        f"            damping={up}_DAMPING,",
        f"            armature={up}_ARMATURE,",
        "        ),",
        "    },",
        ")",
        "",
        f"{up}_ACTION_SCALE = {{n: 0.25 * {up}_EFFORT[n] / {up}_STIFFNESS[n] for n in {up}_STIFFNESS}}",
    ] + ([
        "# set in the robot spec (configs/robots/<name>_module.yaml, action_scale) instead of the rule above",
        f"{up}_ACTION_SCALE.update({ {n: float(v) for n, v in scale_set.items()}!r})",
    ] if scale_set else []) + [
        "",
        f"VR_3POINTS_BODY_NAMES = {list(spec['vr_3points_bodies'])!r}",
        f"FOOT_BODY_NAMES = {list(spec['foot_bodies'])!r}",
        "",
    ]
    out = REPO / "sonic_patches" / "robots" / f"{name}.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    roots = [pathlib.Path(p) for p in spec.get("mesh_dirs", [])]
    copy_with_meshes(pathlib.Path(spec["urdf"]), REPO / "sonic_patches" / "assets" / "urdf" / name,
                     f"{name}.urdf", roots)
    copy_with_meshes(pathlib.Path(spec["mjcf"]), REPO / "sonic_patches" / "assets" / "mjcf",
                     f"{name}.xml", roots, mesh_sub=f"{name}_meshes")
    for b in list(spec["vr_3points_bodies"]) + list(spec["foot_bodies"]):
        if b not in il_bodies:
            raise ValueError(f"{b} is not a body of {name}: {il_bodies}")
    print(f"wrote {out}: {len(il_bodies)} bodies, {len(il_dof)} joints; assets in sonic_patches/assets/")
    for n, r in rows.items():
        print(f"  {n:30s} armature {r[0]:.4g} kp {r[1]:8.2f} kd {r[2]:6.2f} effort {r[3]:6.1f} "
              f"vel {r[4]:5.1f} action scale {scale[n]:.3f}{' (set)' if n in scale_set else ''}")


if __name__ == "__main__":
    main()
