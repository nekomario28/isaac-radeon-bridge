#!/usr/bin/env python3
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: audit-native-sensor-backend.py /path/to/isaac-sim")

isaac = Path(sys.argv[1]).expanduser().resolve()
readelf = shutil.which("readelf")
if not readelf:
    raise SystemExit("readelf is required")

CUDA_PREFIXES = (
    "libcuda.so", "libcudart.so", "libnvrtc.so", "libnvJitLink.so",
    "libnvvm.so", "libcupti.so", "libcublas", "libcurand.so",
    "libcudnn", "libnccl", "libnvidia-ml.so", "libnvoptix.so",
    "libnvcuvid.so",
)

def needed(path: Path):
    cp = subprocess.run(
        [readelf, "-d", str(path)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if cp.returncode:
        return {"ok": False, "error": cp.stderr.strip(), "needed": []}
    libs = sorted(set(re.findall(r"Shared library: \[([^\]]+)\]", cp.stdout)))
    return {"ok": True, "error": None, "needed": libs}

def is_native_candidate(p: Path):
    return p.is_file() and (
        ".so" in p.name or ".plugin" in p.name
    )

roots = []
for base in (isaac / "exts", isaac / "extscache"):
    if not base.exists():
        continue
    for p in sorted(base.glob("isaacsim.sensors.experimental.physics*")):
        if p.is_dir():
            roots.append(p.resolve())

# de-duplicate symlinked cache entries
roots = list(dict.fromkeys(roots))

report = {
    "isaac_root": str(isaac),
    "extension_roots": [],
    "summary": {
        "extension_count": len(roots),
        "binding_count": 0,
        "backend_plugin_count": 0,
        "binding_cuda_hardlink_count": 0,
        "backend_cuda_hardlink_count": 0,
    },
}

for root in roots:
    bindings = []
    backends = []

    for p in root.rglob("*"):
        if not is_native_candidate(p):
            continue
        name = p.name.lower()
        rel = str(p.relative_to(root))
        if "_physics_sensors" in name:
            bindings.append(p)
        if (
            "sensors.experimental.physics" in name
            and ("plugin" in name or p.parent.name == "bin")
            and "_physics_sensors" not in name
        ):
            backends.append(p)

    def records(paths, base_root=root):
        out = []
        seen = set()
        for p in sorted(paths):
            try:
                key = p.resolve()
            except OSError:
                key = p
            if key in seen:
                continue
            seen.add(key)
            dep = needed(p)
            cuda_needed = [
                lib for lib in dep["needed"]
                if lib.startswith(CUDA_PREFIXES)
            ]
            out.append({
                "path": str(p),
                "relative_path": str(p.relative_to(base_root)),
                "readelf_ok": dep["ok"],
                "readelf_error": dep["error"],
                "needed": dep["needed"],
                "cuda_nvidia_needed": cuda_needed,
            })
        return out

    b = records(bindings)
    n = records(backends)
    report["summary"]["binding_count"] += len(b)
    report["summary"]["backend_plugin_count"] += len(n)
    report["summary"]["binding_cuda_hardlink_count"] += sum(
        bool(x["cuda_nvidia_needed"]) for x in b
    )
    report["summary"]["backend_cuda_hardlink_count"] += sum(
        bool(x["cuda_nvidia_needed"]) for x in n
    )

    report["extension_roots"].append({
        "path": str(root),
        "bindings": b,
        "backend_plugins": n,
    })

report["direct_binding_candidate"] = bool(
    report["summary"]["binding_count"] and report["summary"]["backend_plugin_count"]
)
report["native_backend_looks_cuda_free"] = bool(
    report["direct_binding_candidate"]
    and report["summary"]["binding_cuda_hardlink_count"] == 0
    and report["summary"]["backend_cuda_hardlink_count"] == 0
)

print(json.dumps(report, indent=2))
