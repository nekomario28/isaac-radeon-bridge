#!/usr/bin/env python3
"""Compare direct dependency surfaces of two Kit app TOML files."""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

NVIDIA_PREFIXES = (
    "omni.hydra.rtx", "omni.rtx", "omni.sensors.nv", "omni.replicator.nv",
    "isaacsim.sensors.rtx", "isaacsim.sensors.experimental.rtx",
    "isaacsim.robot_motion.cumotion",
)


def deps(path: Path) -> set[str]:
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    return {str(k) for k in (cfg.get("dependencies") or {}).keys()}


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare-kit-profiles.py <baseline.kit> <candidate.kit>")
    a, b = map(lambda x: Path(x).expanduser(), sys.argv[1:])
    for p in (a, b):
        if not p.is_file():
            raise SystemExit(f"Kit app not found: {p}")
    da, db = deps(a), deps(b)
    added = sorted(db - da)
    removed = sorted(da - db)
    print(json.dumps({
        "baseline": str(a.resolve()),
        "candidate": str(b.resolve()),
        "baseline_dependency_count": len(da),
        "candidate_dependency_count": len(db),
        "added": added,
        "removed": removed,
        "candidate_nvidia_direct": sorted(
            d for d in db if any(d.startswith(p) for p in NVIDIA_PREFIXES)
        ),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
