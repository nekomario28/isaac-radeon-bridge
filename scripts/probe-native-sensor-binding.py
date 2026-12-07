#!/usr/bin/env python3
"""Probe the official experimental physics native binding without importing
isaacsim.sensors.experimental.physics.__init__.

The parent package eagerly imports .impl, which can be blocked by
isaacsim.core.experimental.prims on non-CUDA systems. This probe instead:
1. locates the installed extension package,
2. loads its Carbonite backend plugin explicitly,
3. loads _physics_sensors by file path under its compiled module name,
4. acquires/releases each native interface without authoring high-level sensors.
"""

import asyncio
import importlib.util
import json
import os
import sys
import time
import tomllib
from pathlib import Path

import carb
import omni.kit.app

EXT_NAME = "isaacsim.sensors.experimental.physics"
EXPECTED_VERSION = "3.0.2"  # Isaac Sim 6.0.1 pinned package
INTERFACES = (
    ("imu", "acquire_imu_sensor_interface", "release_imu_sensor_interface"),
    ("contact", "acquire_contact_sensor_interface", "release_contact_sensor_interface"),
    ("effort", "acquire_effort_sensor_interface", "release_effort_sensor_interface"),
    ("joint_state", "acquire_joint_state_sensor_interface", "release_joint_state_sensor_interface"),
    ("raycast", "acquire_raycast_sensor_interface", "release_raycast_sensor_interface"),
)


def _manifest_version(path: Path):
    manifest = path / "config/extension.toml"
    if not manifest.is_file():
        return None
    try:
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        return str(data.get("package", {}).get("version", "") or "")
    except Exception:
        return None


def _find_extension_path(manager):
    # Prefer the exact extension shipped directly in the requested Isaac root.
    # If that is absent, only accept an unambiguous package matching the pinned
    # Isaac Sim 6.0.1 extension version. Never choose by lexical path order.
    isaac_root_raw = os.environ.get("ISAAC_RADEON_ISAAC_ROOT", "")
    isaac_root = Path(isaac_root_raw).expanduser().resolve() if isaac_root_raw else None
    preferred = (
        isaac_root / "exts" / EXT_NAME
        if isaac_root is not None else None
    )

    candidates = []
    if preferred is not None and preferred.is_dir():
        candidates.append(preferred)

    for ext in manager.get_extensions():
        name = str(ext.get("name") or ext.get("package", {}).get("name") or "")
        ext_id = str(ext.get("id") or ext.get("package_id") or "")
        path = ext.get("path")
        if (name == EXT_NAME or ext_id.startswith(EXT_NAME + "-")) and path:
            candidates.append(Path(str(path)))

    unique = []
    seen = set()
    for candidate in candidates:
        try:
            key = candidate.resolve()
        except Exception:
            key = candidate
        if key not in seen and (candidate / "config/extension.toml").is_file():
            seen.add(key)
            unique.append(candidate)

    if preferred is not None and preferred.is_dir():
        preferred_version = _manifest_version(preferred)
        if preferred_version != EXPECTED_VERSION:
            raise RuntimeError(
                f"{preferred} has version {preferred_version!r}; expected "
                f"{EXPECTED_VERSION!r} for Isaac Sim 6.0.1"
            )
        return preferred

    pinned = [p for p in unique if _manifest_version(p) == EXPECTED_VERSION]
    if len(pinned) == 1:
        return pinned[0]
    if len(pinned) > 1:
        raise RuntimeError(
            "ambiguous native sensor extension candidates for pinned version "
            f"{EXPECTED_VERSION}: {[str(p) for p in pinned]}"
        )
    if unique:
        raise RuntimeError(
            f"no {EXT_NAME} candidate matches pinned version {EXPECTED_VERSION}; "
            f"found: {[(str(p), _manifest_version(p)) for p in unique]}"
        )
    return None


def _find_native_files(root: Path):
    bindings = sorted(
        p for p in root.rglob("_physics_sensors*.so*")
        if p.is_file()
    )
    plugins = sorted(
        p for p in (root / "bin").glob("*")
        if p.is_file()
        and "sensors.experimental.physics" in p.name
        and "plugin" in p.name
    )
    return bindings, plugins


def _load_binding(binding: Path):
    # PYBIND11_MODULE is named _physics_sensors, so the import spec must use
    # that exact final module name.
    name = "_physics_sensors"
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, str(binding))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create import spec for {binding}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


async def main():
    app = omni.kit.app.get_app()
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and not app.is_app_ready():
        await app.next_update_async()

    out = {
        "app_ready": bool(app.is_app_ready()),
        "extension_path": None,
        "expected_extension_version": EXPECTED_VERSION,
        "binding_path": None,
        "backend_plugins": [],
        "carbonite_load_ok": False,
        "binding_load_ok": False,
        "interfaces": {},
    }

    manager = app.get_extension_manager()
    try:
        root = _find_extension_path(manager)
        if root is None:
            raise RuntimeError(f"installed extension not found: {EXT_NAME}")
        out["extension_path"] = str(root)
        out["extension_version"] = _manifest_version(root)

        bindings, plugins = _find_native_files(root)
        out["backend_plugins"] = [str(p) for p in plugins]
        if not bindings:
            raise RuntimeError("_physics_sensors native binding not found")
        if not plugins:
            raise RuntimeError("native sensor backend plugin not found")

        binding = bindings[0]
        out["binding_path"] = str(binding)

        framework = carb.get_framework()
        framework.load_plugins(
            loaded_file_wildcards=[p.name for p in plugins],
            search_paths=sorted({str(p.parent) for p in plugins}),
        )
        out["carbonite_load_ok"] = True

        mod = _load_binding(binding)
        out["binding_load_ok"] = True

        acquired = []
        try:
            for label, acquire_name, release_name in INTERFACES:
                row = {
                    "acquire_symbol": hasattr(mod, acquire_name),
                    "release_symbol": hasattr(mod, release_name),
                    "acquired": False,
                    "error": None,
                }
                try:
                    if not row["acquire_symbol"] or not row["release_symbol"]:
                        raise AttributeError(f"missing {acquire_name}/{release_name}")
                    obj = getattr(mod, acquire_name)()
                    row["acquired"] = obj is not None
                    if obj is not None:
                        acquired.append((obj, getattr(mod, release_name)))
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                out["interfaces"][label] = row
        finally:
            for obj, release in reversed(acquired):
                try:
                    release(obj)
                except Exception as exc:
                    out.setdefault("release_errors", []).append(
                        f"{type(exc).__name__}: {exc}"
                    )

    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"

    out["all_interfaces_acquired"] = bool(
        out["interfaces"]
        and all(x.get("acquired") for x in out["interfaces"].values())
    )
    out["direct_native_sensor_ready"] = bool(
        out["app_ready"]
        and out["carbonite_load_ok"]
        and out["binding_load_ok"]
        and out["all_interfaces_acquired"]
        and not out.get("release_errors")
    )
    print("NATIVE_SENSOR_BINDING_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["direct_native_sensor_ready"] else 6)


asyncio.ensure_future(main())
