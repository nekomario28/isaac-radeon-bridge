# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Zero-config Kit extension that makes official Isaac Sim USD scenes work on AMD Radeon.

Whenever any stage is opened (via Content Browser, Assets Browser, SimReady Explorer,
File -> Open, drag-and-drop, or Python `open_stage()`), this extension silently:
  1. Deactivates NVIDIA RTX-only sensor/render-product OmniGraph nodes in the
     stage's Session Layer (never modifying or dirtying the source USD).
  2. Preserves all native PhysX, articulation, and ROS 2 OmniGraph nodes intact.
  3. Routes discovered RTX ROS 2 sensor topics to `isaac.radeon.ros2.cpu` if present.
  4. Enables `UsdLux.ShadowAPI` on DistantLights when no shadow light is active yet.

Opt out at any time with `ISAAC_RADEON_DISABLE_AUTOROUTE=1`.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile

import carb
import omni.ext
import omni.kit.app
import omni.usd


def _ensure_compat_python_path() -> None:
    repo_root = os.environ.get("ISAAC_RADEON_BRIDGE_ROOT", "").strip()
    candidates = []
    if repo_root:
        candidates.append(Path(repo_root) / "compat" / "python")
    candidates.append(Path(__file__).resolve().parents[3] / "compat" / "python")
    for c in candidates:
        if c.is_dir() and str(c) not in sys.path:
            sys.path.insert(0, str(c))


class RadeonStageAutoRouteExtension(omni.ext.IExt):
    def on_startup(self, _ext_id: str) -> None:
        self._sub = None
        self._last_key: tuple[str, int] | None = None
        if os.environ.get("ISAAC_RADEON_DISABLE_AUTOROUTE", "0") == "1":
            return
        _ensure_compat_python_path()
        ctx = omni.usd.get_context()
        if ctx is None:
            return
        self._sub = ctx.get_stage_event_stream().create_subscription_to_pop(
            self._on_stage_event,
            name="isaac.radeon.stage.autoroute",
        )
        # Handle a stage that may already be open when the extension starts.
        if ctx.get_stage() is not None:
            asyncio.ensure_future(self._route_current_stage_async())

    def on_shutdown(self) -> None:
        self._sub = None
        self._last_key = None

    def _on_stage_event(self, event) -> None:
        opened = int(omni.usd.StageEventType.OPENED)
        loaded = int(omni.usd.StageEventType.ASSETS_LOADED)
        closing = int(omni.usd.StageEventType.CLOSING)
        if event.type == closing:
            self._last_key = None
            return
        if event.type in (opened, loaded):
            asyncio.ensure_future(self._route_current_stage_async())

    async def _route_current_stage_async(self) -> None:
        try:
            app = omni.kit.app.get_app()
            if app is not None:
                await app.next_update_async()
            ctx = omni.usd.get_context()
            if ctx is None:
                return
            stage = ctx.get_stage()
            if stage is None:
                return

            stage_url = str(ctx.get_stage_url() or stage.GetRootLayer().identifier or "<in-memory>")
            prim_count = sum(1 for _ in stage.Traverse())
            key = (stage_url, prim_count)
            if key == self._last_key or prim_count <= 2:
                return
            self._last_key = key

            from usd_rtx_router import route_stage_in_place

            routed = route_stage_in_place(
                stage,
                disable_rtx_nodes=True,
                enable_shadows=os.environ.get("ISAAC_RADEON_DISABLE_STORM_SHADOWS", "0") != "1",
                use_session_layer=True,
                source_path=stage_url,
            )
            disabled = routed["disabled_rtx_nodes"]
            rtx_sensor_nodes = [
                n for n in routed["report"]["rtx_nodes"]
                if n.get("category") in ("rtx_lidar", "rtx_camera")
            ]

            ros2_enabled = False
            cfg_path = ""
            if rtx_sensor_nodes and os.environ.get("ISAAC_RADEON_AUTOROUTE_ROS2", "1") != "0":
                cfg_file = Path(tempfile.gettempdir()) / f"isaac-radeon-bridge-{os.getpid()}.yaml"
                cfg_file.write_text(routed["bridge_config_yaml"], encoding="utf-8")
                cfg_path = str(cfg_file)
                os.environ["ISAAC_RADEON_ROS2_CONFIG"] = cfg_path
                ext_mgr = app.get_extension_manager() if app is not None else None
                if ext_mgr is not None:
                    if not ext_mgr.is_extension_enabled("isaac.radeon.ros2.cpu"):
                        ext_mgr.set_extension_enabled_immediate("isaac.radeon.ros2.cpu", True)
                    ros2_enabled = bool(ext_mgr.is_extension_enabled("isaac.radeon.ros2.cpu"))

            if disabled or routed["shadow_enabled_lights"]:
                summary = {
                    "stage": stage_url,
                    "native_ros2_nodes": len(routed["report"]["native_ros2_nodes"]),
                    "disabled_rtx_nodes": len(disabled),
                    "shadow_enabled_lights": routed["shadow_enabled_lights"],
                    "recommended_topics": routed["report"]["recommended_topics"],
                    "ros2_bridge_enabled": ros2_enabled,
                    "bridge_config_path": cfg_path,
                }
                carb.log_info(f"[isaac.radeon.stage.autoroute] {json.dumps(summary, sort_keys=True)}")
                if os.environ.get("ISAAC_RADEON_AUTOROUTE_VERBOSE", "0") == "1":
                    print("ISAAC_RADEON_STAGE_AUTOROUTE=" + json.dumps(summary, sort_keys=True), flush=True)
        except Exception as exc:
            carb.log_warn(f"[isaac.radeon.stage.autoroute] non-fatal stage inspection error: {exc}")
