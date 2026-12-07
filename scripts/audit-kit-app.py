#!/usr/bin/env python3
"""Static audit of one Kit application TOML file."""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

NVIDIA_PREFIXES = (
    "omni.hydra.rtx",
    "omni.rtx",
    "omni.sensors.nv",
    "omni.replicator.nv",
    "isaacsim.sensors.rtx",
    "isaacsim.sensors.experimental.rtx",
    "isaacsim.robot_motion.cumotion",
)
EXPERIMENTAL_PREFIXES = (
    "isaacsim.core.experimental",
    "isaacsim.robot.experimental",
    "isaacsim.robot_motion.experimental",
    "isaacsim.sensors.experimental",
)
PHYSICS_PREFIXES = (
    "omni.physx",
    "omni.physics",
    "isaacsim.sensors.physics",
    "isaacsim.sensors.physx",
)


def analyze(path: Path) -> dict:
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    deps = sorted(str(k) for k in (cfg.get("dependencies") or {}).keys())
    settings = cfg.get("settings") or {}
    return {
        "path": str(path.resolve()),
        "package": cfg.get("package") or {},
        "dependency_count": len(deps),
        "dependencies": deps,
        "nvidia_direct_dependencies": [
            d for d in deps if any(d.startswith(p) for p in NVIDIA_PREFIXES)
        ],
        "experimental_direct_dependencies": [
            d for d in deps if any(d.startswith(p) for p in EXPERIMENTAL_PREFIXES)
        ],
        "physics_direct_dependencies": [
            d for d in deps if any(d.startswith(p) for p in PHYSICS_PREFIXES)
        ],
        "renderer_enabled": settings.get("renderer", {}).get("enabled")
            if isinstance(settings.get("renderer"), dict) else settings.get("renderer.enabled"),
        "top_level_setting_keys": sorted(str(k) for k in settings.keys()),
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: audit-kit-app.py /path/to/app.kit")
    path = Path(sys.argv[1]).expanduser()
    if not path.is_file():
        raise SystemExit(f"Kit app not found: {path}")
    print(json.dumps(analyze(path), indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
