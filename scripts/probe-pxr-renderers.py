#!/usr/bin/env python3
import asyncio
import json
import carb
import omni.kit.app

async def main():
    app = omni.kit.app.get_app()
    for _ in range(20):
        await app.next_update_async()
    s = carb.settings.get_settings()
    out = {
        "app_ready": bool(app.is_app_ready()),
        "renderer_enabled": s.get("/renderer/enabled"),
        "pxr_renderers": s.get("/pxr/renderers"),
        "pxr_rendermode": s.get("/pxr/rendermode"),
        "multitick": s.get("/rtx/hydra/supportMultiTickRate"),
    }
    print("PXR_RENDERER_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0)

asyncio.ensure_future(main())
