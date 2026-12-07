#!/usr/bin/env python3
import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

EXPECTED_REVOLUTE = [
    "joint0",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "gripper",
]
EXPECTED_FIXED = ["tcp_fixed"]


def add_proxy_dynamics(link: ET.Element) -> None:
    name = link.attrib.get("name", "")
    # Remove unvalidated upstream physical records and any geometry if a future
    # upstream snapshot adds it. P12 is a kinematic/import/provider smoke gate,
    # not a claim that these proxy dynamics match the physical robot.
    for tag in ("inertial", "collision", "visual"):
        for child in list(link.findall(tag)):
            link.remove(child)

    mass = 1.0 if name == "base_link" else 0.25
    side = 0.04 if name == "base_link" else (0.025 if "gripper" in name else 0.018)
    inertia_value = max(1.0e-5, mass * side * side / 6.0)

    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": f"{mass:.9g}"})
    ET.SubElement(
        inertial,
        "inertia",
        {
            "ixx": f"{inertia_value:.9g}",
            "ixy": "0",
            "ixz": "0",
            "iyy": f"{inertia_value:.9g}",
            "iyz": "0",
            "izz": f"{inertia_value:.9g}",
        },
    )

    collision = ET.SubElement(link, "collision", {"name": "p12_proxy_collision"})
    ET.SubElement(collision, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    geometry = ET.SubElement(collision, "geometry")
    ET.SubElement(geometry, "box", {"size": f"{side:.9g} {side:.9g} {side:.9g}"})


def validate_joint_contract(root: ET.Element) -> None:
    revolute = []
    fixed = []
    for joint in root.findall("joint"):
        name = joint.attrib.get("name")
        kind = joint.attrib.get("type")
        if kind == "revolute":
            revolute.append(name)
            axis = joint.find("axis")
            limit = joint.find("limit")
            if axis is None or limit is None:
                raise SystemExit(f"joint {name}: missing axis or limit")
            xyz = [float(v) for v in axis.attrib["xyz"].split()]
            norm = math.sqrt(sum(v * v for v in xyz))
            if abs(norm - 1.0) > 1.0e-6:
                raise SystemExit(f"joint {name}: non-unit axis {xyz}")
            lower = float(limit.attrib["lower"])
            upper = float(limit.attrib["upper"])
            if not lower < upper:
                raise SystemExit(f"joint {name}: invalid limit {lower}..{upper}")
        elif kind == "fixed":
            fixed.append(name)

    if revolute != EXPECTED_REVOLUTE:
        raise SystemExit(f"unexpected revolute joint contract: {revolute}")
    if fixed != EXPECTED_FIXED:
        raise SystemExit(f"unexpected fixed joint contract: {fixed}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()

    tree = ET.parse(args.source)
    root = tree.getroot()
    if root.tag != "robot" or root.attrib.get("name") not in {
        "dual_scorpion_left",
        "dual_scorpion_right",
    }:
        raise SystemExit(f"unexpected Dual Scorpion robot root: {root.attrib!r}")

    validate_joint_contract(root)
    for link in root.findall("link"):
        add_proxy_dynamics(link)

    # Re-check that proxy generation did not change the upstream joint contract.
    validate_joint_contract(root)
    root.insert(
        0,
        ET.Comment(
            "P12 proxy dynamics: upstream joint frames/axes/limits preserved; "
            "mass/inertia/collision are deterministic smoke-test proxies only."
        ),
    )

    args.dest.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(args.dest, encoding="utf-8", xml_declaration=True)
    print(f"P12_PROXY_URDF={args.dest}")
    print(f"P12_PROXY_ROBOT={root.attrib['name']}")
    print("P12_PROXY_DYNAMICS=EXPLICIT_NONPHYSICAL_SMOKE")
    print("P12_PROXY_JOINT_CONTRACT=PASS")


if __name__ == "__main__":
    main()
