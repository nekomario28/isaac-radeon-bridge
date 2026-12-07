#!/usr/bin/env python3
"""Capability probe intended to run inside Kit via --exec.
It does not instantiate RTX sensors. It records which AMD-safe/fallback layers are importable.
"""
import asyncio
import importlib
import json
import time

import carb
import omni.kit.app


def try_import(name):
    try:
        mod = importlib.import_module(name)
        return {"ok": True, "module": mod}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


async def main():
    app = omni.kit.app.get_app()
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and not app.is_app_ready():
        await app.next_update_async()

    out = {
        "app_ready": bool(app.is_app_ready()),
        "settings": {},
        "physx": {},
        "physics_sensor_extension": {},
        "native_sensor_binding": {},
        "viewport": {},
        "policy": {
            "rtx_sensor_extension": "not loaded by this probe; RTX Lidar/Radar/Acoustic are NVIDIA RTX paths",
        },
    }

    settings = carb.settings.get_settings()
    for key in (
        "/rtx/hydra/supportMultiTickRate",
        "/renderer/enabled",
        "/renderer/multiGpu/enabled",
        "/exts/omni.kit.compatibility_mode/stormOnly",
        "/exts/omni.kit.compatibility_mode/disableRaytracing",
        "/exts/omni.kit.compatibility_mode/enableRendererCompatibilityMode",
    ):
        try:
            out["settings"][key] = settings.get(key)
        except Exception as exc:
            out["settings"][key] = f"ERROR: {exc}"

    # Low-level PhysX scene query: preferred first fallback for range/occlusion.
    physx = try_import("omni.physx")
    out["physx"]["module_import"] = physx["ok"]
    if physx["ok"]:
        try:
            q = physx["module"].get_physx_scene_query_interface()
            out["physx"]["scene_query"] = q is not None
            out["physx"]["raycast_closest"] = hasattr(q, "raycast_closest")
            out["physx"]["raycast_any"] = hasattr(q, "raycast_any")
        except Exception as exc:
            out["physx"]["scene_query_error"] = f"{type(exc).__name__}: {exc}"

    out["native_sensor_binding"]["policy"] = (
        "tested separately by run-native-sensor-binding.sh to avoid parent-package eager imports"
    )

    # High-level physics sensor API. It is CPU-physics based, but on this port its
    # Python dependency graph may still be blocked by a hard-linked libcuda plugin.
    ps = try_import("isaacsim.sensors.experimental.physics")
    out["physics_sensor_extension"]["module_import"] = ps["ok"]
    if ps["ok"]:
        for symbol in (
            "ContactSensor", "EffortSensor", "IMUSensor", "JointStateSensor", "RaycastSensor",
            "Contact", "IMU", "Raycast",
        ):
            out["physics_sensor_extension"][symbol] = hasattr(ps["module"], symbol)
    else:
        out["physics_sensor_extension"]["error"] = ps.get("error")

    vu = try_import("omni.kit.viewport.utility")
    out["viewport"]["utility_import"] = vu["ok"]
    if vu["ok"]:
        try:
            vp = vu["module"].get_active_viewport()
            out["viewport"]["active"] = vp is not None
            if vp is not None:
                for attr in ("hydra_engine", "render_mode", "resolution", "full_resolution", "render_product_path", "camera_path", "fps"):
                    try:
                        val = getattr(vp, attr)
                        out["viewport"][attr] = str(val) if attr in ("camera_path",) else val
                    except Exception as exc:
                        out["viewport"][attr] = f"ERROR: {exc}"
                out["viewport"]["capture_to_buffer_available"] = hasattr(vu["module"], "capture_viewport_to_buffer")
                out["viewport"]["capture_to_file_available"] = hasattr(vu["module"], "capture_viewport_to_file")
                out["viewport"]["add_aov_available"] = hasattr(vu["module"], "add_aov_to_viewport")
        except Exception as exc:
            out["viewport"]["error"] = f"{type(exc).__name__}: {exc}"

    out["fallback_ready"] = bool(
        out["app_ready"]
        and out["physx"].get("scene_query")
        and out["physx"].get("raycast_closest")
        and out["viewport"].get("utility_import")
    )
    out["highlevel_physics_ready"] = bool(
        out["physics_sensor_extension"].get("module_import")
    )
    print("SENSORY_PROBE_JSON=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["fallback_ready"] else 5)


asyncio.ensure_future(main())
