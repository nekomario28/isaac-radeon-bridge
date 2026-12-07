#!/usr/bin/env python3
import asyncio
import json
import time

import carb
import omni.kit.app
from pxr import Plug

UNEXPECTED_PREFIXES = (
    "omni.hydra.rtx",
    "omni.rtx",
    "omni.sensors.nv",
    "omni.replicator.nv",
    "isaacsim.sensors.rtx",
    "isaacsim.sensors.experimental.rtx",
)

async def wait_ready(app, timeout_s=30.0):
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
    enumeration_error = None

    try:
        for ext in manager.get_extensions():
            if ext.get("enabled"):
                name = ext.get("name") or ext.get("package_id") or ext.get("id")
                if name:
                    enabled.append(str(name))
    except Exception as exc:
        enumeration_error = f"{type(exc).__name__}: {exc}"

    settings = carb.settings.get_settings()
    renderer_enabled = settings.get("/renderer/enabled")
    pxr_rendermode = settings.get("/pxr/rendermode")
    multitick = settings.get("/rtx/hydra/supportMultiTickRate")
    renderer_is_pxr = "pxr" in str(renderer_enabled).lower()
    storm_selected = str(pxr_rendermode) == "HdStormRendererPlugin"
    multitick_off = multitick is False

    storm_plug_discovered = False
    storm_plug_loaded = False
    storm_plug_error = None
    try:
        storm_plug = Plug.Registry().GetPluginWithName("hdStorm")
        storm_plug_discovered = storm_plug is not None
        if storm_plug is not None:
            storm_plug_loaded = bool(storm_plug.IsLoaded() or storm_plug.Load())
    except Exception as exc:
        storm_plug_error = f"{type(exc).__name__}: {exc}"

    unexpected = sorted(
        name for name in enabled
        if any(name.startswith(prefix) for prefix in UNEXPECTED_PREFIXES)
    )
    out = {
        "app_ready": ready,
        "renderer_enabled": renderer_enabled,
        "renderer_is_pxr": renderer_is_pxr,
        "pxr_rendermode": pxr_rendermode,
        "storm_selected": storm_selected,
        "multitick": multitick,
        "multitick_off": multitick_off,
        "enabled_extension_count": len(enabled),
        "enabled_extensions": sorted(enabled),
        "extension_enumeration_error": enumeration_error,
        "unexpected_nvidia_extensions": unexpected,
        "storm_plug_discovered": storm_plug_discovered,
        "storm_plug_loaded": storm_plug_loaded,
        "storm_plug_error": storm_plug_error,
    }
    print("PXR_CORE_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    ok = (
        ready
        and enumeration_error is None
        and renderer_is_pxr
        and storm_selected
        and multitick_off
        and not unexpected
        and storm_plug_discovered
        and storm_plug_loaded
    )
    app.post_uncancellable_quit(0 if ok else 3)

asyncio.ensure_future(main())
