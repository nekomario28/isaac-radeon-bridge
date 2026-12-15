#!/usr/bin/env python3
"""Static ELF dependency inventory for an Isaac Sim installation.

The targeted groups answer "where is NVIDIA/CUDA hard-linked?". The global
SONAME inventory also reports dependencies which are absent from both the
system ldconfig index and every bundled Isaac library basename. That second
result is a strong host-ABI warning, but still not a substitute for the Kit
loader because a plugin may be intentionally optional.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: audit-native-deps.py /path/to/isaac-sim")

root = Path(sys.argv[1]).expanduser().resolve()
readelf = shutil.which("readelf")
if readelf is None:
    raise SystemExit("readelf is required (binutils) for native dependency audit")

search_roots = [root / "exts", root / "extscache", root / "kit"]
important = re.compile(
    r"^(?:libcuda\.so(?:\.\d+)*|libnvidia-ml\.so(?:\.\d+)*|libnvrtc\.so(?:\.\d+)*|"
    r"libnvJitLink\.so(?:\.\d+)*|libcudart\.so(?:\.\d+)*|libcublas[^/]*\.so(?:\.\d+)*|"
    r"libcurand\.so(?:\.\d+)*|libcufft\.so(?:\.\d+)*|libcusparse\.so(?:\.\d+)*|"
    r"libcusolver\.so(?:\.\d+)*|libnpp[^/]*\.so(?:\.\d+)*|libnvjpeg\.so(?:\.\d+)*|"
    r"libnvrtc-builtins\.so(?:\.\d+)*|libnvvm\.so(?:\.\d+)*|libcupti\.so(?:\.\d+)*|"
    r"libcudnn[^/]*\.so(?:\.\d+)*|libnccl\.so(?:\.\d+)*|libnvcuvid\.so(?:\.\d+)*|"
    r"libnvidia-encode\.so(?:\.\d+)*|libnvidia-opticalflow\.so(?:\.\d+)*|"
    r"libnvoptix\.so(?:\.\d+)*|libxml2\.so\.2)$"
)

candidates = []
bundled_basenames = set()
seen = set()
for base in search_roots:
    if not base.exists():
        continue
    for so in base.rglob("*.so*"):
        if not so.is_file():
            continue
        bundled_basenames.add(so.name)
        try:
            key = str(so.resolve())
        except Exception:
            key = str(so)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(so)


def inspect(path: Path):
    try:
        cp = subprocess.run(
            [readelf, "-d", str(path)],
            env={**os.environ, "LC_ALL": "C"},
            capture_output=True,
            text=True,
            timeout=6,
        )
    except Exception as exc:
        return path, None, f"{type(exc).__name__}: {exc}"
    if cp.returncode:
        # Some files with .so in the name are linker scripts/non-ELF resources.
        return path, None, f"readelf rc={cp.returncode}"
    needed = sorted(set(re.findall(r"Shared library: \[([^\]]+)\]", cp.stdout)))
    return path, needed, None

rows = []
all_needed = Counter()
readelf_failures = 0
with ThreadPoolExecutor(max_workers=min(16, max(1, len(candidates)))) as pool:
    for path, needed, _error in pool.map(inspect, candidates):
        if needed is None:
            readelf_failures += 1
            continue
        all_needed.update(needed)
        hits = [n for n in needed if important.match(n)]
        if hits:
            try:
                rel = str(path.relative_to(root))
            except ValueError:
                rel = str(path)
            rows.append({"path": rel, "needed": hits})

rows.sort(key=lambda r: r["path"])
summary = Counter()
for row in rows:
    summary.update(row["needed"])

system_sonames = set()
ldconfig = shutil.which("ldconfig")
if ldconfig:
    cp = subprocess.run([ldconfig, "-p"], capture_output=True, text=True)
    if cp.returncode == 0:
        for line in cp.stdout.splitlines():
            m = re.match(r"\s*(\S+\.so(?:\.\S+)*)\s+\(", line)
            if m:
                system_sonames.add(m.group(1))

strong_unresolved = []
if system_sonames:
    strong_unresolved = sorted(
        name for name in all_needed
        if name not in system_sonames and name not in bundled_basenames
    )

families = {
    "cuda_driver": sum(v for k, v in summary.items() if k.startswith("libcuda.so")),
    "nvml": sum(v for k, v in summary.items() if k.startswith("libnvidia-ml.so")),
    "cuda_runtime_or_jit": sum(
        v for k, v in summary.items()
        if k.startswith(("libnvrtc.so", "libnvJitLink.so", "libcudart.so", "libnvvm.so"))
    ),
    "cuda_math": sum(
        v for k, v in summary.items()
        if k.startswith((
            "libcublas", "libcurand.so", "libcufft.so", "libcusparse.so",
            "libcusolver.so", "libnpp", "libnvjpeg.so", "libcudnn", "libnccl.so",
        ))
    ),
    "cuda_profiling": sum(v for k, v in summary.items() if k.startswith("libcupti.so")),
    "video_cuda": sum(
        v for k, v in summary.items()
        if k.startswith(("libnvcuvid.so", "libnvidia-encode.so"))
    ),
    "optical_flow": sum(
        v for k, v in summary.items() if k.startswith("libnvidia-opticalflow.so")
    ),
    "optix_driver": sum(v for k, v in summary.items() if k.startswith("libnvoptix.so")),
    "libxml2_legacy": summary.get("libxml2.so.2", 0),
}

print(json.dumps({
    "root": str(root),
    "scanned_so_candidates": len(candidates),
    "readelf_non_elf_or_failures": readelf_failures,
    "system_soname_index_available": bool(system_sonames),
    "all_needed_unique_count": len(all_needed),
    "strong_unresolved_sonames": strong_unresolved,
    "summary": dict(sorted(summary.items())),
    "families": families,
    "plugins": rows,
    "policy": (
        "strong_unresolved_sonames are absent from both ldconfig and all bundled "
        "Isaac *.so* basenames; optional plugins may still make an unresolved SONAME non-fatal"
    ),
}, indent=2))
