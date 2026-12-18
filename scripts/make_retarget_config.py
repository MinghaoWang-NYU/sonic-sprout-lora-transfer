#!/usr/bin/env python3
"""Set up a new robot for NVIDIA SOMA Retargeter without its GUI: the steps of the Robot
Configurator (documentation/robot-configurator.md), scripted with the configurator's own code.

1. register: copy the robot's URDF and the meshes it references into
   <retargeter>/assets/robotics/<vendor>/<name>/desc and write manifest.json;
2. load the robot, put it in the calibration zero pose, map SOMA joints to robot links;
3. set the human-to-robot scale (robot bounding-box height / SOMA height, or pelvis heights, or a
   number) and compute the per-joint offsets from the zero poses;
4. write the scaler, retargeter and post-processing configs (Robot Configurator "Save Configs").

Run with the retargeter's environment (it imports app/tools/robot_config_generator.py):
  uv --project $P3/ext/soma-retargeter run python scripts/make_retarget_config.py spec.yaml

Spec (YAML):
  name: fauna_sprout            # registry name (retarget_target); also the config file names
  vendor: fauna                 # folder level only
  urdf: /abs/path/robot.urdf    # omit to reuse an already registered description
  mesh_dirs: [/abs/path/meshes] # extra folders searched for mesh files (besides the URDF's folder)
  zero_pose: {joint: radians}   # URDF joint (or child link) names; match SOMA's zero pose: legs
                                # straight, arms down, elbows bent ~90 deg with forearms forward;
                                # unlisted joints stay at 0
  mapping: {Hips: pelvis, ...}  # SOMA joint -> robot body link; unlisted SOMA joints unmapped
  weights: {LeftFoot: [30, 2]}  # optional [t_weight, r_weight] per SOMA joint
  template: unitree_g1          # optional: start weights, IK parameters and smooth-filter masks
                                # (translated through the mapping) from this robot's config
  smooth_filter: {link: [W, L, U]}  # optional, added to / overriding the template's masks
  scale: bbox                   # bbox | pelvis | <number>
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import sys

import yaml

class _NoViewer:
    """Stands in for the Newton viewer: attributes and calls all succeed and do nothing."""

    def __call__(self, *args, **kwargs):
        return _NoViewer()

    def __getattr__(self, name):
        return _NoViewer()

    def __bool__(self):
        return False


def register(retargeter: pathlib.Path, spec: dict) -> pathlib.Path:
    """Copy the URDF + referenced meshes into the user robot folder and write the manifest."""
    target = retargeter / "assets" / "robotics" / spec["vendor"] / spec["name"]
    desc = target / "desc"
    (desc / "meshes").mkdir(parents=True, exist_ok=True)
    urdf = pathlib.Path(spec["urdf"])
    text = urdf.read_text()
    roots = [urdf.parent] + [pathlib.Path(p) for p in spec.get("mesh_dirs", [])]
    missing = []

    def repl(m):
        ref = m.group(1)
        rel = re.sub(r"^package://[^/]*/", "", ref)
        rel = rel[len("file://"):] if rel.startswith("file://") else rel
        for root in roots:
            for cand in (root / rel, root / pathlib.Path(rel).name,
                         root / "meshes" / pathlib.Path(rel).name):
                if cand.is_file():
                    shutil.copy2(cand, desc / "meshes" / cand.name)
                    return f'filename="meshes/{cand.name}"'
        missing.append(ref)
        return m.group(0)

    text = re.sub(r'filename="([^"]+)"', repl, text)
    if missing:
        raise FileNotFoundError(f"meshes not found: {missing[:5]} ... ({len(missing)} total)")
    (desc / urdf.name).write_text(text)
    manifest = target / "manifest.json"
    data = json.loads(manifest.read_text()) if manifest.exists() else {}
    data.update({"name": spec["name"], "desc": {"urdf_path": f"desc/{urdf.name}"}})
    manifest.write_text(json.dumps(data, indent=4))
    print(f"[p3] registered {spec['name']} in {target}")
    return target


def template_settings(registry, template: str, mapping: dict) -> tuple[dict, dict, dict]:
    """Weights per SOMA joint, top-level IK parameters and smooth masks (links translated through
    the SOMA mapping) from an existing robot's retargeter config."""
    entry = registry.get(template)
    cfg = json.loads((pathlib.Path(entry.manifest_dir) / entry.retarget_configs["soma"]).read_text())
    table = cfg.get("ik_match_table", {})
    weights = {j: [v["t_weight"], v["r_weight"]] for j, v in table.items()}
    keep = ("num_initialization_frames", "num_stabilization_frames", "ik_iterations",
            "joint_limit_weight", "smooth_joint_filter_weight")
    params = {k: cfg[k] for k in keep if k in cfg}
    link_to_joint = {v["t_body"]: j for j, v in table.items()}
    masks = {}
    for link, vals in cfg.get("smooth_joint_filter_objective_body_masks", {}).items():
        j = link_to_joint.get(link)
        if j and mapping.get(j):
            masks[mapping[j]] = vals
    return weights, params, masks


def urdf_joint_children(retargeter: pathlib.Path, spec: dict) -> dict:
    """{URDF joint name: child link name} for the robot's registered description."""
    import xml.etree.ElementTree as ET
    desc = retargeter / "assets" / "robotics" / spec["vendor"] / spec["name"] / "desc"
    urdfs = sorted(desc.glob("*.urdf"))
    if not urdfs:
        return {}
    root = ET.parse(urdfs[0]).getroot()
    return {j.get("name"): j.find("child").get("link") for j in root.iter("joint")
            if j.find("child") is not None}


def main() -> None:
    spec = yaml.safe_load(pathlib.Path(sys.argv[1]).read_text())
    retargeter = pathlib.Path(spec.get("retargeter", "/local_data/mw5945/project3/ext/soma-retargeter"))
    sys.path[:0] = [str(retargeter / "app" / "tools"), str(retargeter)]
    if spec.get("urdf"):
        register(retargeter, spec)

    import numpy as np
    import robot_config_generator as rcg
    from soma_retargeter.robotics.robot_registry import registry as robot_registry

    robot_registry.add_search_path(str(retargeter / "assets" / "robotics"))
    robot_registry.reload()

    config = rcg.load_json(retargeter / "app" / "tools" / "assets" / "robot_configurator" /
                           "robot_config_generator_config.json")
    app = rcg.Viewer(_NoViewer(), config)  # no window: every viewer call is a no-op
    app._load_robot(spec["name"])
    if app.current_robot != spec["name"]:
        raise RuntimeError(f"could not load {spec['name']}")

    # zero pose: the configurator names each degree of freedom after its child link, so a URDF
    # joint name is translated to its child link first
    q = app.default_joint_q.copy()
    index = {name: q_idx for name, q_idx, _, _ in app.dof_joints}
    child = urdf_joint_children(retargeter, spec)
    for joint, value in (spec.get("zero_pose") or {}).items():
        joint = joint if joint in index else child.get(joint, joint)
        if joint not in index:
            raise KeyError(f"zero_pose: {joint} is not a revolute joint of {spec['name']} "
                           f"(joints: {sorted(index)})")
        q[index[joint]] = float(value)
    app.current_joint_q = q
    app._sync_robot_fk()

    # mapping and weights
    mapping = spec["mapping"]
    for j in app.mapping_body_idx:
        app.mapping_body_idx[j] = 0
    for j, link in mapping.items():
        if j not in app.mapping_body_idx:
            raise KeyError(f"mapping: {j} is not a SOMA joint ({list(app.mapping_body_idx)})")
        if link not in app.body_link_names:
            raise KeyError(f"mapping: {link} is not a body of {spec['name']}")
        app.mapping_body_idx[j] = app.body_link_names.index(link)
    weights, params, masks = ({}, {}, {})
    if spec.get("template"):
        weights, params, masks = template_settings(robot_registry, spec["template"], mapping)
    weights.update(spec.get("weights") or {})
    for j, w in weights.items():
        if j in app.mapping_weights:
            app.mapping_weights[j] = [float(w[0]), float(w[1])]
    masks.update(spec.get("smooth_filter") or {})
    app.smooth_filter_masks = {link: [float(v) for v in vals] for link, vals in masks.items()}
    if params:
        app.config["default_ik_params"].update(params)

    # scale + offsets
    scale = spec.get("scale", "bbox")
    ratio = {"bbox": app._default_scale_from_bbox, "pelvis": app._default_scale_from_pelvis}.get(
        scale, lambda: float(scale))()
    if ratio is None:
        raise RuntimeError(f"could not compute the {scale} scale")
    app._apply_scale(float(ratio))
    print(f"[p3] human_scale_ratio = {ratio:.4f}; offsets for {len(app.human_offset_transforms)} joints")

    # drop any previous configs so the post-processing config is rebuilt from this mapping
    entry = robot_registry.get(spec["name"])
    for f in (pathlib.Path(entry.manifest_dir) / "configs").glob("*.json"):
        f.unlink()
    app.retargeter_config_path = None
    app.retargeter_config = {}
    app._save_configs()
    print(f"[p3] configs written to {pathlib.Path(entry.manifest_dir) / 'configs'}")
    np.set_printoptions(precision=3, suppress=True)


if __name__ == "__main__":
    main()
