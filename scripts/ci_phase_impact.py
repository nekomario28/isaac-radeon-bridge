#!/usr/bin/env python3
"""Conservative phase-impact classifier for self-hosted hardware Gates.

Phase-tagged files route to the owning phase/dependency closure. Any non-static
file without a recognized phase tag is treated as shared and routes to every
hardware phase. This deliberately prefers an occasional extra Gate over a false
negative that could skip a required hardware regression.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP = ROOT / "ci" / "phase-impact.json"
PHASE_TOKEN = re.compile(r"(?<![A-Za-z0-9])p(6|7|8|9|1[0-9]|2[0-2])(?![0-9])", re.IGNORECASE)


def load_map(path: Path = DEFAULT_MAP) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _matches_action_glob(path: str, pattern: str) -> bool:
    """Approximate the GitHub Actions path-filter behavior used by this repo.

    Python fnmatch requires a slash for ``**/`` while Actions permits that
    prefix to match zero directory levels. Check both forms so root files such
    as README.md agree with the workflow filter ``**/*.md``.
    """
    if fnmatch.fnmatch(path, pattern):
        return True
    if pattern.startswith("**/"):
        return fnmatch.fnmatch(path, pattern[3:])
    return False


def _is_static(path: str, patterns: Iterable[str]) -> bool:
    normalized = path.replace("\\", "/")
    return any(_matches_action_glob(normalized, pattern) for pattern in patterns)


def phase_tags(path: str, known_phases: Iterable[str]) -> set[str]:
    known = set(known_phases)
    return {f"p{match.group(1)}".lower() for match in PHASE_TOKEN.finditer(path) if f"p{match.group(1)}".lower() in known}


def classify(paths: Iterable[str], config: dict | None = None) -> list[str]:
    config = config or load_map()
    phases = list(config["hardware_phases"])
    static_patterns = config["static_only_patterns"]
    workflow_inputs = {phase: set(inputs) for phase, inputs in config["workflow_inputs"].items()}

    affected: set[str] = set()
    saw_shared = False
    for raw in paths:
        path = raw.strip()
        if not path:
            continue
        if _is_static(path, static_patterns):
            continue
        tags = phase_tags(path, phases)
        if not tags:
            saw_shared = True
            continue
        for workflow_phase, inputs in workflow_inputs.items():
            if tags & inputs:
                affected.add(workflow_phase)

    if saw_shared:
        affected.update(phases)
    return [phase for phase in phases if phase in affected]


def ignored_phase_patterns(workflow_phase: str, config: dict | None = None) -> list[str]:
    config = config or load_map()
    allowed = set(config["workflow_inputs"][workflow_phase])
    return [f"**/*{phase}*" for phase in config["hardware_phases"] if phase not in allowed]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", help="Changed repository paths. If omitted, read newline-delimited paths from stdin.")
    parser.add_argument("--map", dest="map_path", type=Path, default=DEFAULT_MAP)
    args = parser.parse_args()
    paths = args.paths
    if not paths:
        import sys
        paths = [line.rstrip("\n") for line in sys.stdin]
    config = load_map(args.map_path)
    print(json.dumps({"affected_phases": classify(paths, config)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
