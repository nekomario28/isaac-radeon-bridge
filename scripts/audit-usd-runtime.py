#!/usr/bin/env python3
import json
import re
import subprocess
import sys
import shutil
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: audit-usd-runtime.py /path/to/isaac-sim")

isaac = Path(sys.argv[1]).expanduser().resolve()
nm_bin = shutil.which("nm")
readelf_bin = shutil.which("readelf")
if nm_bin is None or readelf_bin is None:
    missing = [name for name, value in (("nm", nm_bin), ("readelf", readelf_bin)) if value is None]
    raise SystemExit("binutils tools required: " + ", ".join(missing))
bins = sorted(isaac.glob("extscache/omni.usd.libs-*/bin"))
required = [
    "libusd_tf.so",
    "libusd_sdf.so",
    "libusd_vt.so",
    "libusd_hd.so",
    "libusd_hf.so",
    "libusd_plug.so",
]
renderer = ["libusd_hdStorm.so", "libusd_hgi.so", "libusd_hgiVulkan.so", "libusd_hdEmbree.so"]

out = {"isaac_root": str(isaac), "runtime_candidates": []}
for b in bins:
    entry = {
        "bin": str(b),
        "required": {name: (b / name).exists() for name in required},
        "renderer": {name: (b / name).exists() for name in renderer},
        "tf_namespace": [],
        "storm_needed": [],
        "embree_needed": [],
    }
    tf = b / "libusd_tf.so"
    if tf.exists():
        cp = subprocess.run(
            [nm_bin, "-D", "--defined-only", str(tf)],
            capture_output=True, text=True
        )
        entry["tf_namespace"] = sorted(set(
            re.findall(r"pxrInternal_v0_[A-Za-z0-9_]+", cp.stdout)
        ))[:20]
    storm = b / "libusd_hdStorm.so"
    if storm.exists():
        cp = subprocess.run([readelf_bin, "-d", str(storm)], capture_output=True, text=True)
        entry["storm_needed"] = sorted(set(
            re.findall(r"Shared library: \[([^\]]+)\]", cp.stdout)
        ))
    embree = b / "libusd_hdEmbree.so"
    if embree.exists():
        cp = subprocess.run([readelf_bin, "-d", str(embree)], capture_output=True, text=True)
        entry["embree_needed"] = sorted(set(
            re.findall(r"Shared library: \[([^\]]+)\]", cp.stdout)
        ))
    out["runtime_candidates"].append(entry)

out["complete_core_count"] = sum(
    all(e["required"].values()) for e in out["runtime_candidates"]
)
out["embree_cpu_candidate_count"] = sum(
    e["renderer"]["libusd_hdEmbree.so"] for e in out["runtime_candidates"]
)
out["storm_vulkan_candidate_count"] = sum(
    e["renderer"]["libusd_hdStorm.so"] and e["renderer"]["libusd_hgiVulkan.so"]
    for e in out["runtime_candidates"]
)
print(json.dumps(out, indent=2))
