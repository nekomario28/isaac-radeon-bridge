#!/usr/bin/env python3
import json
import re
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit("usage: probe-usd-dev-match.py /path/to/isaac-sim /path/to/usd-release")

isaac = Path(sys.argv[1]).expanduser().resolve()
dev = Path(sys.argv[2]).expanduser().resolve()
pxr_h = dev / "include/pxr/pxr.h"

out = {
    "isaac_root": str(isaac),
    "usd_dev_root": str(dev),
    "header_exists": pxr_h.exists(),
    "header_major": None,
    "header_minor": None,
    "header_patch": None,
    "header_version": None,
    "expected_namespace_fragment": None,
    "runtime_candidates": [],
    "runtime_namespaces": [],
    "match": False,
}

if not pxr_h.exists():
    print("USD_DEV_MATCH=" + json.dumps(out))
    raise SystemExit(2)

text = pxr_h.read_text(errors="replace")

def macro(name):
    m = re.search(rf"^\s*#\s*define\s+{re.escape(name)}\s+([0-9]+)\b", text, re.M)
    return int(m.group(1)) if m else None

major = macro("PXR_MAJOR_VERSION")
minor = macro("PXR_MINOR_VERSION")
patch = macro("PXR_PATCH_VERSION")
version = macro("PXR_VERSION")

out["header_major"] = major
out["header_minor"] = minor
out["header_patch"] = patch
out["header_version"] = version

# OpenUSD 25.11 ships PXR_MAJOR_VERSION=0, PXR_MINOR_VERSION=25,
# PXR_PATCH_VERSION=11, while its internal namespace is v0_25_11.
if major is not None and minor is not None and patch is not None:
    out["expected_namespace_fragment"] = f"pxrInternal_v{major}_{minor}_{patch}"

for b in sorted(isaac.glob("extscache/omni.usd.libs-*/bin")):
    tf = b / "libusd_tf.so"
    if not tf.exists():
        continue
    out["runtime_candidates"].append(str(b))
    cp = subprocess.run(
        ["nm", "-D", "-C", str(tf)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    found = sorted(set(
        re.findall(r"pxrInternal_v[0-9_]+__pxrReserved__", cp.stdout)
    ))
    out["runtime_namespaces"].extend(found[:32])

out["runtime_namespaces"] = sorted(set(out["runtime_namespaces"]))
frag = out["expected_namespace_fragment"]
out["match"] = bool(
    frag
    and any(frag in ns for ns in out["runtime_namespaces"])
    and len(out["runtime_candidates"]) >= 1
)

print("USD_DEV_MATCH=" + json.dumps(out, ensure_ascii=False))
raise SystemExit(0 if out["match"] else 3)
