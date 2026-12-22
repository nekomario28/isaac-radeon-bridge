"""Does the bridge's Hydra render plugin load into this Isaac Sim's process?  (No GPU needed.)

    python.sh plugin_load.py --out OUT.json --plugin-dir <bridge>/build/hd-radeon-pathtracer/plugin

Registers the plugin folder with USD's plugin registry and loads it the way Hydra would: every symbol
must resolve against this release's USD libraries and the plugin's types must register. It does not
create a render delegate (that needs Vulkan ray query), so nothing is rendered.
"""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--plugin-dir", required=True)
ap.add_argument("--physics", default="none")
ap.add_argument("--kit-arg", action="append", default=[])
args, _ = ap.parse_known_args()
res = {"ok": False, "plugin_dir": args.plugin_dir, "isaac_root": os.environ.get("ISAAC_ROOT")}
code = 1
try:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "extra_args": list(args.kit_arg)})
    from pxr import Plug, Tf

    declared = json.load(open(os.path.join(args.plugin_dir, "plugInfo.json")))
    types = [t for p in declared.get("Plugins", []) for t in p.get("Info", {}).get("Types", {})]
    Plug.Registry().RegisterPlugins(args.plugin_dir)   # no effect when the launcher registered the plugin already
    found = {}
    for t in types:
        ty = Tf.Type.FindByName(t)
        pl = None if ty.isUnknown else Plug.Registry().GetPluginForType(ty)
        found[t] = None if pl is None else {"plugin": pl.name, "path": pl.path, "loaded": bool(pl.Load()), "is_loaded": bool(pl.isLoaded)}
    res["types"] = found
    try:
        from pxr import UsdImagingGL
        res["hydra_renderer_plugins"] = [str(x) for x in UsdImagingGL.Engine.GetRendererPlugins()]
    except Exception as exc:  # informational only
        res["hydra_renderer_plugins"] = "not listed: " + repr(exc)[:160]
    res["ok"] = bool(found) and all(v and v["loaded"] and v["is_loaded"] for v in found.values())
    code = 0 if res["ok"] else 1
except Exception as exc:  # noqa: BLE001
    res["error"] = repr(exc); res["traceback"] = traceback.format_exc()[-1500:]
json.dump(res, open(args.out, "w"), indent=1, default=str)
print(("PLUGIN_LOAD_OK " if res["ok"] else "PLUGIN_LOAD_FAILED ") + json.dumps({k: v for k, v in res.items() if k != "traceback"}, default=str)[:900], flush=True)
sys.stdout.flush()
os._exit(code)
