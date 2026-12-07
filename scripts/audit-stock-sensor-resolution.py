#!/usr/bin/env python3
import json
import os
import re
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: audit-stock-sensor-resolution.py /path/to/isaac-sim")

isaac = Path(sys.argv[1]).expanduser().resolve()
roots = []
for base in (isaac / "exts", isaac / "extscache"):
    if base.exists():
        roots.extend(sorted(base.glob("isaacsim.sensors.experimental.physics*")))

plugins = []
for root in roots:
    if not root.is_dir():
        continue
    for p in root.rglob("*"):
        if (
            p.is_file()
            and "sensors.experimental.physics" in p.name
            and "plugin" in p.name
            and "_physics_sensors" not in p.name
        ):
            plugins.append(p.resolve())
plugins = list(dict.fromkeys(plugins))

libdirs = [
    isaac / "kit",
    isaac / "kit/python/lib",
]
for base in (isaac / "exts", isaac / "extscache"):
    if base.exists():
        for p in base.glob("*"):
            b = p / "bin"
            if b.is_dir():
                libdirs.append(b)

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ":".join(
    str(p) for p in libdirs if p.is_dir()
) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

rows = []
all_missing = set()
for plugin in plugins:
    cp = subprocess.run(
        ["ldd", str(plugin)],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
    )
    missing = sorted(set(
        re.findall(r"^\s*(\S+)\s+=>\s+not found\s*$", cp.stdout, re.M)
    ))
    all_missing.update(missing)
    rows.append({
        "plugin": str(plugin),
        "ldd_exit": cp.returncode,
        "missing": missing,
    })

cuda_prefixes = (
    "libcuda.so", "libcudart.so", "libnvrtc.so", "libnvJitLink.so",
    "libnvidia-ml.so", "libnvoptix.so", "libcublas", "libcurand.so",
)
non_cuda_missing = sorted(
    lib for lib in all_missing
    if not lib.startswith(cuda_prefixes)
)

out = {
    "plugins": rows,
    "missing_all": sorted(all_missing),
    "missing_non_cuda": non_cuda_missing,
    "only_cuda_nvidia_missing": bool(all_missing) and not non_cuda_missing,
    "fully_resolved": bool(plugins) and not all_missing,
}
print(json.dumps(out, indent=2))
