#!/usr/bin/env python3
"""Best-effort static dependency audit for installed Kit extension manifests.

This does not replace Kit's solver. It deliberately unions dependencies across
all locally installed candidate versions with the same inferred extension name,
which is conservative and useful for spotting RTX/CUDA dependency fan-out
without starting extensions or requiring a GPU.
"""
import json
import re
import sys
import tomllib
from collections import defaultdict, deque
from pathlib import Path

DEFAULT_ROOTS = (
    "omni.hydra.pxr",
    "omni.kit.compatibility_mode",
    "omni.kit.viewport.utility",
    "omni.kit.viewport.window",
    "omni.physx",
    "omni.usd",
)

NVIDIA_PREFIXES = (
    "omni.hydra.rtx",
    "omni.rtx",
    "omni.sensors.nv",
    "omni.replicator.nv",
    "isaacsim.sensors.rtx",
    "isaacsim.sensors.experimental.rtx",
    "isaacsim.robot_motion.cumotion",
)

def infer_name(ext_root: Path, cfg: dict) -> str:
    basename = ext_root.name
    version = str(cfg.get("package", {}).get("version", "") or "")
    if version:
        marker = "-" + version
        pos = basename.find(marker)
        if pos > 0:
            return basename[:pos]
    # Registry packages usually start name-version. Fall back conservatively.
    m = re.match(r"^(.+?)-\d+(?:\.\d+)+", basename)
    return m.group(1) if m else basename

def load_records(isaac: Path):
    roots = [
        isaac / "exts",
        isaac / "extscache",
        isaac / "extsDeprecated",
        isaac / "extsUser",
        isaac / "kit" / "exts",
        isaac / "kit" / "extscore",
    ]
    records = defaultdict(list)
    parse_errors = []
    seen = set()

    for base in roots:
        if not base.exists():
            continue
        for manifest in base.rglob("extension.toml"):
            try:
                real = manifest.resolve()
            except Exception:
                real = manifest
            if real in seen:
                continue
            seen.add(real)

            try:
                cfg = tomllib.loads(manifest.read_text(encoding="utf-8"))
            except Exception as exc:
                parse_errors.append({
                    "path": str(manifest),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue

            ext_root = manifest.parent.parent if manifest.parent.name == "config" else manifest.parent
            name = infer_name(ext_root, cfg)
            deps = []
            for dep_name, dep_spec in (cfg.get("dependencies", {}) or {}).items():
                optional = isinstance(dep_spec, dict) and bool(dep_spec.get("optional", False))
                deps.append({"name": str(dep_name), "optional": optional})

            records[name].append({
                "name": name,
                "version": str(cfg.get("package", {}).get("version", "") or ""),
                "path": str(ext_root),
                "manifest": str(manifest),
                "dependencies": sorted(deps, key=lambda item: item["name"]),
            })

    return records, parse_errors

def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: audit-extension-manifests.py /path/to/isaac-sim [root-extension ...]"
        )
    isaac = Path(sys.argv[1]).expanduser().resolve()
    roots = tuple(sys.argv[2:]) or DEFAULT_ROOTS
    records, parse_errors = load_records(isaac)

    queue = deque(roots)
    visited = set()
    missing = []
    edges = []
    candidate_details = {}

    while queue:
        name = queue.popleft()
        if name in visited:
            continue
        visited.add(name)

        candidates = records.get(name, [])
        if not candidates:
            missing.append(name)
            continue

        candidate_details[name] = candidates
        dep_seen = set()
        for candidate in candidates:
            for dep in candidate["dependencies"]:
                key = (name, dep["name"], dep["optional"])
                if key not in dep_seen:
                    dep_seen.add(key)
                    edges.append({
                        "from": name,
                        "to": dep["name"],
                        "optional": dep["optional"],
                    })
                # Optional dependencies are not enabled merely by being declared.
                if not dep["optional"]:
                    queue.append(dep["name"])

    suspicious = sorted(
        name for name in visited
        if any(name.startswith(prefix) for prefix in NVIDIA_PREFIXES)
    )

    print(json.dumps({
        "isaac_root": str(isaac),
        "roots": list(roots),
        "visited_count": len(visited),
        "visited": sorted(visited),
        "nvidia_suspicious": suspicious,
        "missing_local_manifests": sorted(set(missing)),
        "edges": sorted(edges, key=lambda e: (e["from"], e["to"], e["optional"])),
        "candidates": candidate_details,
        "parse_errors": parse_errors,
        "policy": (
            "Conservative static union of non-optional dependencies across local "
            "candidate versions; Kit precache/solver remains authoritative."
        ),
    }, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
