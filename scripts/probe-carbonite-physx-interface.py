#!/usr/bin/env python3
import json

import carb
import omni.kit.app


def safe_value(obj):
    try:
        return repr(obj)
    except Exception as exc:
        return f"<{type(exc).__name__}: {exc}>"


def public_attrs(obj):
    try:
        return sorted(name for name in dir(obj) if not name.startswith("_"))
    except Exception:
        return []


def scalar_attr(obj, name):
    try:
        value = getattr(obj, name)
    except Exception:
        return None
    if callable(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return safe_value(value)


def dump_version(version):
    if version is None:
        return None
    out = {"repr": safe_value(version), "attrs": public_attrs(version)}
    for field in ("major", "minor", "patch"):
        value = scalar_attr(version, field)
        if value is not None:
            out[field] = value
    return out


def dump_interface(iface):
    out = {"repr": safe_value(iface), "attrs": public_attrs(iface)}
    for field in ("name", "interface_name"):
        value = scalar_attr(iface, field)
        if value is not None:
            out[field] = value
    try:
        out["version"] = dump_version(getattr(iface, "version"))
    except Exception as exc:
        out["version_error"] = f"{type(exc).__name__}: {exc}"
    return out


def dump_plugin(plugin):
    out = {"repr": safe_value(plugin), "attrs": public_attrs(plugin)}
    for field in ("name", "interface_count", "dependency_count", "lib_path", "libPath"):
        value = scalar_attr(plugin, field)
        if value is not None:
            out[field] = value

    try:
        impl = getattr(plugin, "impl")
        impl_out = {"repr": safe_value(impl), "attrs": public_attrs(impl)}
        for field in ("name", "description", "author", "build"):
            value = scalar_attr(impl, field)
            if value is not None:
                impl_out[field] = value
        out["impl"] = impl_out
    except Exception as exc:
        out["impl_error"] = f"{type(exc).__name__}: {exc}"

    try:
        interfaces = list(getattr(plugin, "interfaces"))
        out["interfaces"] = [dump_interface(i) for i in interfaces]
    except Exception as exc:
        out["interfaces_error"] = f"{type(exc).__name__}: {exc}"
    return out


app = omni.kit.app.get_app()
out = {"physx_plugins": [], "framework_attrs": []}
try:
    fw = carb.get_framework()
    out["framework_type"] = type(fw).__name__
    out["framework_attrs"] = public_attrs(fw)
    plugins = list(fw.get_plugins())
    out["plugin_count"] = len(plugins)

    selected = []
    for plugin in plugins:
        dumped = dump_plugin(plugin)
        haystack = json.dumps(dumped, ensure_ascii=False, default=str).lower()
        if "omni.physx" in haystack or "physx.plugin" in haystack:
            selected.append(dumped)
    out["physx_plugins"] = selected
except BaseException as exc:
    out["error"] = f"{type(exc).__name__}: {exc}"

print("CARBONITE_PHYSX_INTERFACE_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
app.post_uncancellable_quit(0)
