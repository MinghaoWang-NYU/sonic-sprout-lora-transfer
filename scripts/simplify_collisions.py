#!/usr/bin/env python3
"""Give selected URDF links one collision shape: the link's visual mesh (which the Isaac Lab URDF
importer turns into a convex hull), instead of their detailed collision pieces.

Sprout's grippers have 12-13 collision pieces per link (housing, pads, TPU fingers: 50 of the robot's
88 collision shapes), made for grasping. Locomotion tracking never grasps, so each gripper link keeps
one convex shape, which makes the simulation cheaper with self-collisions on.

  python scripts/simplify_collisions.py <in.urdf> <out.urdf> [--links REGEX]
"""

from __future__ import annotations

import argparse
import copy
import re
import xml.etree.ElementTree as ET


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("urdf")
    ap.add_argument("out")
    ap.add_argument("--links", default=r".*_gripper_(lower|upper)_link",
                    help="links (full-match regex) that get their visual mesh as the only collision")
    args = ap.parse_args()

    tree = ET.parse(args.urdf)
    before = after = 0
    changed = []
    for link in tree.getroot().findall("link"):
        cols = link.findall("collision")
        before += len(cols)
        if not re.fullmatch(args.links, link.get("name")):
            after += len(cols)
            continue
        visuals = link.findall("visual")
        if len(visuals) != 1:
            raise ValueError(f"{link.get('name')}: expected one visual, found {len(visuals)}")
        for c in cols:
            link.remove(c)
        col = ET.SubElement(link, "collision")
        for child in visuals[0]:
            if child.tag in ("origin", "geometry"):
                col.append(copy.deepcopy(child))
        after += 1
        changed.append(f"{link.get('name')} ({len(cols)} -> 1)")
    ET.indent(tree, space="  ")
    tree.write(args.out, encoding="utf-8", xml_declaration=True)
    print(f"{args.out}: collision shapes {before} -> {after}; " + ", ".join(changed))


if __name__ == "__main__":
    main()
