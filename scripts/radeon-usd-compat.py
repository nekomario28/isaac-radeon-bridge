#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI tool to inspect and seamlessly route external NVIDIA Isaac Sim USDs for AMD Radeon.

Usage:
  ./scripts/radeon-usd-compat.py inspect scene.usd [--json]
  ./scripts/radeon-usd-compat.py emit-config scene.usd -o bridge.yaml
  ./scripts/radeon-usd-compat.py route scene.usd -o scene.radeon.usda [--emit-config bridge.yaml]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
COMPAT_PY = REPO / "compat" / "python"
if str(COMPAT_PY) not in sys.path:
    sys.path.insert(0, str(COMPAT_PY))


def _ensure_pxr_or_reexec() -> None:
    try:
        from pxr import Sdf, Usd  # noqa: F401
        return
    except Exception:
        pass
    if os.environ.get("_ISAAC_RADEON_USD_COMPAT_REEXEC") == "1":
        print(
            "pxr (OpenUSD) could not be imported. Run via ./python.sh scripts/radeon-usd-compat.py "
            "or install usd-core / run ./scripts/run-isaaclab-radeon.sh --bootstrap.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    candidates = [
        REPO / "_deps" / "isaaclab-venv" / "bin" / "python",
        REPO / "python.sh",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            env = os.environ.copy()
            env["_ISAAC_RADEON_USD_COMPAT_REEXEC"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            os.execve(str(cand), [str(cand), __file__, *sys.argv[1:]], env)

    print(
        "pxr (OpenUSD) not found in system python. Run with: ./python.sh scripts/radeon-usd-compat.py ...",
        file=sys.stderr,
    )
    raise SystemExit(2)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect and seamlessly route standard NVIDIA Isaac Sim USD scenes on AMD Radeon."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect USD stage for RTX sensor nodes and robot structure.")
    p_ins.add_argument("usd_path", help="Input USD/USDA/USDC/USDZ path.")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON report.")

    p_cfg = sub.add_parser("emit-config", help="Generate isaac.radeon.ros2.cpu YAML config from USD.")
    p_cfg.add_argument("usd_path", help="Input USD path.")
    p_cfg.add_argument("-o", "--output", default="-", help="Output YAML path (or '-' for stdout).")

    p_route = sub.add_parser("route", help="Create non-destructive Radeon overlay .usda routing RTX nodes.")
    p_route.add_argument("usd_path", help="Input USD path.")
    p_route.add_argument("-o", "--output", required=True, help="Output overlay .usda path.")
    p_route.add_argument("--emit-config", default="", help="Optional path to write Radeon ROS 2 bridge YAML.")
    p_route.add_argument("--no-shadows", action="store_true", help="Do not auto-enable UsdLux.ShadowAPI.")
    p_route.add_argument("--json", action="store_true", help="Emit JSON result.")

    args = parser.parse_args()
    _ensure_pxr_or_reexec()

    from pxr import Usd  # type: ignore
    from usd_rtx_router import build_bridge_config_yaml, create_routed_overlay_usd, inspect_stage

    in_path = Path(args.usd_path).resolve()
    if not in_path.is_file():
        print(f"USD file not found: {in_path}", file=sys.stderr)
        return 2

    if args.cmd == "inspect":
        stage = Usd.Stage.Open(str(in_path))
        report = inspect_stage(stage, source_path=str(in_path))
        data = report.to_dict()
        if args.json:
            print(json.dumps(data, indent=2, sort_keys=True))
        else:
            print(f"=== USD Radeon Compatibility Report: {in_path.name} ===")
            print(f"Total active prims : {data['total_prims']}")
            print(f"Articulation roots : {data['articulation_roots'] or ['<none>']}")
            print(f"Joints             : {data['joint_count']}")
            print(f"Cameras            : {data['cameras'] or ['<none>']}")
            print(f"Native ROS 2 nodes : {len(data['native_ros2_nodes'])} (work as-is via C++ isaacsim.ros2.bridge)")
            for n in data["native_ros2_nodes"]:
                print(f"  [NATIVE OK] {n['prim_path']} ({n['node_type']})")
            print(f"RTX sensor nodes   : {len(data['rtx_nodes'])} (auto-routed to Vulkan Ray-Query / Hydra Storm)")
            for r in data["rtx_nodes"]:
                print(
                    f"  [ROUTE ->]  {r['prim_path']} ({r['node_type']}) "
                    f"topic={r['topic_name'] or '-'} frame={r['frame_id'] or '-'} -> {r['routed_to']}"
                )
            if data["recommended_topics"]:
                print(f"Mapped topics      : {data['recommended_topics']}")
        return 0

    if args.cmd == "emit-config":
        stage = Usd.Stage.Open(str(in_path))
        report = inspect_stage(stage, source_path=str(in_path))
        yaml_text = build_bridge_config_yaml(report)
        if args.output == "-":
            print(yaml_text, end="")
        else:
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(yaml_text, encoding="utf-8")
            print(f"Wrote Radeon ROS 2 bridge config: {out}")
        return 0

    if args.cmd == "route":
        res = create_routed_overlay_usd(
            in_path,
            args.output,
            disable_rtx_nodes=True,
            enable_shadows=not args.no_shadows,
        )
        if args.emit_config:
            cfg_out = Path(args.emit_config)
            cfg_out.parent.mkdir(parents=True, exist_ok=True)
            cfg_out.write_text(res["bridge_config_yaml"], encoding="utf-8")
            res["bridge_config_path"] = str(cfg_out.resolve())
        if args.json:
            print(json.dumps(res, indent=2, sort_keys=True))
        else:
            print(f"Created Radeon overlay USD : {res['overlay_usd']}")
            print(f"Disabled RTX OG nodes      : {len(res['disabled_rtx_nodes'])}")
            print(f"Shadow-enabled lights      : {len(res['shadow_enabled_lights'])}")
            if args.emit_config:
                print(f"Bridge config YAML         : {args.emit_config}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
