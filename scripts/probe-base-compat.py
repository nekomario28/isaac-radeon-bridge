#!/usr/bin/env python3
import asyncio
import json
import time

import carb
import omni.kit.app

NVIDIA_PREFIXES = (
    "omni.hydra.rtx",
    "omni.rtx",
    "omni.sensors.nv",
    "omni.replicator.nv",
    "isaacsim.sensors.rtx",
    "isaacsim.sensors.experimental.rtx",
    "isaacsim.robot_motion.cumotion",
)

async def wait_ready(app, timeout_s=60.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app.is_app_ready():
            return True
        await app.next_update_async()
    return bool(app.is_app_ready())

async def main():
    app = omni.kit.app.get_app()
    ready = await wait_ready(app)
    manager = app.get_extension_manager()
    enabled = []
    enum_error = None
    try:
        for ext in manager.get_extensions():
            if ext.get("enabled"):
                enabled.append(str(ext.get("name") or ext.get("id") or ext.get("package_id")))
    except Exception as exc:
        enum_error = f"{type(exc).__name__}: {exc}"

    settings = carb.settings.get_settings()
    renderer_enabled = settings.get("/renderer/enabled")
    pxr_rendermode = settings.get("/pxr/rendermode")
    multitick = settings.get("/rtx/hydra/supportMultiTickRate")
    nvidia_enabled = sorted(
        x for x in enabled if any(x.startswith(p) for p in NVIDIA_PREFIXES)
    )
    out = {
        "app_ready": ready,
        "renderer_enabled": renderer_enabled,
        "renderer_is_pxr": "pxr" in str(renderer_enabled).lower(),
        "pxr_rendermode": pxr_rendermode,
        "storm_selected": str(pxr_rendermode) == "HdStormRendererPlugin",
        "multitick": multitick,
        "multitick_off": multitick is False,
        "enabled_extension_count": len(enabled),
        "nvidia_extensions_enabled": nvidia_enabled,
        "extension_enumeration_error": enum_error,
    }
    print("BASE_COMPAT_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    ok = (
        ready
        and out["renderer_is_pxr"]
        and out["storm_selected"]
        and out["multitick_off"]
        and enum_error is None
    )
    app.post_uncancellable_quit(0 if ok else 4)

asyncio.ensure_future(main())
