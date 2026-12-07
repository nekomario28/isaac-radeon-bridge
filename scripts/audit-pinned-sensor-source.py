#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: audit-pinned-sensor-source.py /path/to/isaacsim-source")

source = Path(sys.argv[1]).expanduser().resolve()
ext = source / "source/extensions/isaacsim.sensors.experimental.physics"
plugin = ext / "plugins/isaacsim.sensors.experimental.physics"
premake = ext / "premake5.lua"
if not plugin.is_dir() or not premake.is_file():
    raise SystemExit(f"pinned sensor source is incomplete under {ext}")

suffixes = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh"}
files = sorted(p for p in plugin.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)
cuda_source_files = [str(p.relative_to(source)) for p in files if p.suffix.lower() in {".cu", ".cuh"}]

patterns = {
    "cuda_include": re.compile(r"#\s*include\s*[<\"](?:cuda|nvrtc|cublas|curand|cufft|cusparse|cusolver|npp|nvjpeg)", re.I),
    "cuda_runtime_api": re.compile(r"\bcuda(?:Malloc|Free|Memcpy|Memset|Stream|Event|GetDevice|SetDevice|HostAlloc|DeviceSynchronize)\w*\b"),
    "cuda_driver_api": re.compile(r"\bcu(?:Init|Device|Ctx|Mem|Module|Launch|Stream|Event|GetError)\w*\b"),
}

hits = []
for path in files:
    text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        kinds = [name for name, pattern in patterns.items() if pattern.search(line)]
        if kinds:
            hits.append({
                "path": str(path.relative_to(source)),
                "line": lineno,
                "kinds": kinds,
                "text": line.strip()[:300],
            })

premake_text = premake.read_text(encoding="utf-8", errors="replace")
add_cuda_dependencies = "add_cuda_dependencies()" in premake_text
out = {
    "source_root": str(source),
    "plugin_source_file_count": len(files),
    "cuda_source_files": cuda_source_files,
    "cuda_token_hits": hits,
    "premake_add_cuda_dependencies": add_cuda_dependencies,
    "cpu_only_rebuild_candidate": bool(
        add_cuda_dependencies and not cuda_source_files and not hits
    ),
    "note": (
        "cpu_only_rebuild_candidate is a source-level heuristic only. Real link dependencies, "
        "Carbonite/Kit ABI, transitive headers, and runtime behavior still require build/load tests."
    ),
}
print(json.dumps(out, indent=2, ensure_ascii=False))
