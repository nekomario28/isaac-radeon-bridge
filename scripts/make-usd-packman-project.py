#!/usr/bin/env python3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit(
        "usage: make-usd-packman-project.py <all-deps.packman.xml> <output.packman.xml>"
    )

src, out = map(Path, sys.argv[1:])
root = ET.parse(src).getroot()
pkg = None
for dep in root.iter("dependency"):
    if dep.get("name") == "usd-release":
        pkg = next(dep.iter("package"), None)
        break

if pkg is None:
    raise SystemExit("usd-release package not found")

name, version = pkg.get("name"), pkg.get("version")
if not name or not version:
    raise SystemExit("usd-release package missing name/version")

project = ET.Element("project", {"toolsVersion": "6.0"})
dependency = ET.SubElement(
    project,
    "dependency",
    {"name": "usd-release", "linkPath": "_deps/usd-release"},
)
ET.SubElement(dependency, "package", {"name": name, "version": version})
tree = ET.ElementTree(project)
ET.indent(tree, space="  ")
tree.write(out, encoding="utf-8", xml_declaration=True)

print("name   =", name)
print("version=", version)
print("wrote  =", out)
