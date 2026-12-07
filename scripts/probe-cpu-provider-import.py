#!/usr/bin/env python3
import asyncio
import json

import carb
import omni.kit.app

PROVIDER = "isaac.radeon.primdata.cpu"
PRIMS = "isaacsim.core.experimental.prims"
SETTING = "/exts/isaacsim.core.experimental.prims/prim_data_reader_provider_extension"


async def main():
    app = omni.kit.app.get_app()
    manager = app.get_extension_manager()
    settings = carb.settings.get_settings()

    out = {
        "provider": PROVIDER,
        "provider_setting_written": False,
        "provider_enabled": False,
        "prims_enabled": False,
        "prims_import": False,
        "reader_acquired": False,
        "xform_prim_symbol": False,
        "sensor_package_import": False,
    }

    try:
        settings.set(SETTING, PROVIDER)
        out["provider_setting_written"] = settings.get(SETTING) == PROVIDER

        out["provider_enabled"] = bool(
            manager.set_extension_enabled_immediate(PROVIDER, True)
        )
        if not out["provider_enabled"]:
            raise RuntimeError("failed to enable CPU primdata provider")

        out["prims_enabled"] = bool(
            manager.set_extension_enabled_immediate(PRIMS, True)
        )
        if not out["prims_enabled"]:
            raise RuntimeError("failed to enable experimental.prims")

        import isaacsim.core.experimental.prims as prims
        out["prims_import"] = True
        out["xform_prim_symbol"] = hasattr(prims, "XformPrim")

        from isaacsim.core.experimental.prims.impl.extension import get_prim_data_reader
        out["reader_acquired"] = get_prim_data_reader() is not None

        # This is deliberately a separate capability. It may still fail if the
        # official physics-sensor backend itself has a CUDA hard dependency.
        try:
            import isaacsim.sensors.experimental.physics  # noqa: F401
            out["sensor_package_import"] = True
        except Exception as exc:
            out["sensor_package_error"] = f"{type(exc).__name__}: {exc}"

    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"

    out["provider_import_ready"] = bool(
        out["provider_setting_written"]
        and out["provider_enabled"]
        and out["prims_enabled"]
        and out["prims_import"]
        and out["reader_acquired"]
        and out["xform_prim_symbol"]
    )

    print("CPU_PRIMDATA_PROVIDER_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["provider_import_ready"] else 7)


asyncio.ensure_future(main())
