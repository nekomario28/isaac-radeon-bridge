# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Zero-config Kit extension that makes official Isaac Sim USD scenes & scripts work on AMD Radeon.

Automatically handles BOTH:
  1. Opened USD stages (Content Browser, Assets Browser, SimReady Explorer, File -> Open,
     Python `open_stage()`): deactivates NVIDIA RTX-only OmniGraph sensor nodes in the
     stage's Session Layer (never modifying read-only official S3/local USDs) and enables
     `UsdLux.ShadowAPI` on DistantLights when no shadow light is active yet.
  2. Live simulation playback (`TimelineEventType.PLAY`): discovers any `ROS2CameraHelper`,
     `ROS2CameraInfoHelper`, and `ROS2RtxLidarHelper` OmniGraph nodes (whether loaded from
     USD or created dynamically via `og.Controller.edit()`) and publishes their exact ROS 2
     topics (`Image` rgb8/32FC1, `CameraInfo`, `LaserScan`, `PointCloud2`) using the
     hardware Vulkan Ray-Query P17 backend.

Opt out at any time with `ISAAC_RADEON_DISABLE_AUTOROUTE=1`.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys

import carb
import omni.ext
import omni.kit.app
import omni.timeline
import omni.usd

from .ros2_og_router import RadeonOgSensorRouter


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
        self._stage_sub = None
        self._timeline_sub = None
        self._update_sub = None
        self._last_key: tuple[str, int] | None = None
        self._router = RadeonOgSensorRouter()
        self._playing = False

        if os.environ.get("ISAAC_RADEON_DISABLE_AUTOROUTE", "0") == "1":
            return
        _ensure_compat_python_path()

        ctx = omni.usd.get_context()
        if ctx is not None:
            self._stage_sub = ctx.get_stage_event_stream().create_subscription_to_pop(
                self._on_stage_event,
                name="isaac.radeon.stage.autoroute.stage",
            )
            if ctx.get_stage() is not None:
                asyncio.ensure_future(self._route_current_stage_async())

        tl = omni.timeline.get_timeline_interface()
        if tl is not None:
            self._timeline_sub = tl.get_timeline_event_stream().create_subscription_to_pop(
                self._on_timeline_event,
                name="isaac.radeon.stage.autoroute.timeline",
            )

        app = omni.kit.app.get_app()
        if app is not None:
            self._update_sub = app.get_update_event_stream().create_subscription_to_pop(
                self._on_update,
                name="isaac.radeon.stage.autoroute.update",
            )

    def on_shutdown(self) -> None:
        self._router.stop()
        self._stage_sub = None
        self._timeline_sub = None
        self._update_sub = None
        self._last_key = None
        self._playing = False

    def _on_stage_event(self, event) -> None:
        opened = int(omni.usd.StageEventType.OPENED)
        loaded = int(omni.usd.StageEventType.ASSETS_LOADED)
        closing = int(omni.usd.StageEventType.CLOSING)
        if event.type == closing:
            self._last_key = None
            self._playing = False
            self._router.stop()
            return
        if event.type in (opened, loaded):
            asyncio.ensure_future(self._route_current_stage_async())

    def _on_timeline_event(self, event) -> None:
        play_ev = int(omni.timeline.TimelineEventType.PLAY)
        stop_ev = int(omni.timeline.TimelineEventType.STOP)
        pause_ev = int(omni.timeline.TimelineEventType.PAUSE)
        if event.type == play_ev:
            self._playing = True
            if os.environ.get("ISAAC_RADEON_AUTOROUTE_ROS2", "1") != "0":
                ctx = omni.usd.get_context()
                stage = ctx.get_stage() if ctx is not None else None
                if stage is not None:
                    self._router.start_for_stage(stage)
        elif event.type in (stop_ev, pause_ev):
            self._playing = False
            if event.type == stop_ev:
                self._router.stop()

    def _on_update(self, _event) -> None:
        if not self._playing or not self._router._active:
            return
        try:
            ctx = omni.usd.get_context()
            stage = ctx.get_stage() if ctx is not None else None
            tl = omni.timeline.get_timeline_interface()
            if stage is None or tl is None or not tl.is_playing():
                return
            self._router.step(stage, float(tl.get_current_time()))
        except Exception as exc:
            carb.log_warn(f"[isaac.radeon.stage.autoroute] sensor publish tick warning: {exc}")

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
            if disabled or routed["shadow_enabled_lights"]:
                summary = {
                    "stage": stage_url,
                    "native_ros2_nodes": len(routed["report"]["native_ros2_nodes"]),
                    "disabled_rtx_nodes": len(disabled),
                    "shadow_enabled_lights": routed["shadow_enabled_lights"],
                    "recommended_topics": routed["report"]["recommended_topics"],
                }
                carb.log_info(f"[isaac.radeon.stage.autoroute] {json.dumps(summary, sort_keys=True)}")
                if os.environ.get("ISAAC_RADEON_AUTOROUTE_VERBOSE", "0") == "1":
                    print("ISAAC_RADEON_STAGE_AUTOROUTE=" + json.dumps(summary, sort_keys=True), flush=True)
        except Exception as exc:
            carb.log_warn(f"[isaac.radeon.stage.autoroute] non-fatal stage inspection error: {exc}")
