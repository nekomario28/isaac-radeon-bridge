"""Do the bridge's patches to Isaac Sim's Python still apply on this release?  (No GPU needed.)

    python.sh patch_check.py --out OUT.json

Starts the app, enables the sensor and replicator extensions, imports the modules the bridge patches and
calls the bridge's own patch functions. Each step is recorded on its own, so the output of a working
release (the control) and of a new one can be compared line by line. Nothing is rendered.
"""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--physics", default="none")
ap.add_argument("--kit-arg", action="append", default=[])
args, _ = ap.parse_known_args()
res = {"isaac_root": os.environ.get("ISAAC_ROOT"), "steps": {}}


def step(name, fn):
    try:
        value = fn()
        res["steps"][name] = {"ok": True, "value": value if isinstance(value, (bool, int, str, list, type(None))) else repr(value)[:200]}
    except BaseException as exc:  # noqa: BLE001
        res["steps"][name] = {"ok": False, "error": repr(exc)[:300], "where": traceback.format_exc().strip().splitlines()[-3:-1]}
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    print(f"[patch] {name}: {json.dumps(res['steps'][name], default=str)[:400]}", flush=True)


from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "extra_args": list(args.kit_arg)})
import importlib



def enable(name):
    from isaacsim.core.utils.extensions import enable_extension
    return bool(enable_extension(name))


for ext in ("omni.replicator.core", "isaacsim.sensors.camera", "isaacsim.sensors.rtx", "isaacsim.sensors.experimental.rtx"):
    step(f"enable {ext}", lambda ext=ext: enable(ext))
for _ in range(5):
    app.update()

for mod in ("isaac_radeon_sensors", "isaac_radeon_rtx_sdg", "omni.replicator.core", "isaacsim.sensors.camera",
            "isaacsim.sensors.rtx", "isaacsim.sensors.experimental.rtx"):
    step(f"import {mod}", lambda mod=mod: importlib.import_module(mod).__name__)


def cls_info(module, name):
    c = getattr(importlib.import_module(module), name)
    return f"{c.__module__}.{c.__qualname__} mro={[b.__module__ + '.' + b.__name__ for b in c.__mro__[1:3]]}"


step("sensor aliases", lambda: importlib.import_module("isaac_radeon_sensors").install_official_sensor_aliases())
step("Camera class", lambda: cls_info("isaacsim.sensors.camera", "Camera"))
step("LidarRtx class", lambda: cls_info("isaacsim.sensors.rtx", "LidarRtx"))
step("replicator patch", lambda: importlib.import_module("isaac_radeon_rtx_sdg").patch_loaded_replicator_module(importlib.import_module("omni.replicator.core")))
step("experimental rtx patch", lambda: importlib.import_module("isaac_radeon_rtx_sdg").patch_loaded_experimental_rtx_module(importlib.import_module("isaacsim.sensors.experimental.rtx")))
step("replicator names", lambda: sorted(n for n in ("AnnotatorRegistry", "WriterRegistry", "BasicWriter", "orchestrator", "create") if hasattr(importlib.import_module("omni.replicator.core"), n)))
step("experimental rtx names", lambda: sorted(n for n in dir(importlib.import_module("isaacsim.sensors.experimental.rtx")) if not n.startswith("_"))[:40])
failed = [k for k, v in res["steps"].items() if not v["ok"]]
res["failed"] = failed
json.dump(res, open(args.out, "w"), indent=1, default=str)
print("PATCH_CHECK_DONE failed=" + json.dumps(failed), flush=True)
sys.stdout.flush()
os._exit(0)
