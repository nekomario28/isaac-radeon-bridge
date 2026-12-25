"""Start Isaac Sim through the bridge, report what loaded, and run a small rigid-body check.

Run through a bridge checkout's python.sh (see load-nogpu.sh and README.md in this folder). Each step is written to
--out as soon as it is reached, so a hang or crash shows how far the start got.

    --physics cpu   CPU PhysX (no CUDA anywhere; the GPU-free load check)
    --physics gpu   GPU PhysX through ZLUDA (needs the GPU)
"""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--experience", default="")
ap.add_argument("--physics", choices=["cpu", "gpu", "none"], default="cpu")
ap.add_argument("--steps", type=int, default=90)
ap.add_argument("--kit-arg", action="append", default=[])
args, _ = ap.parse_known_args()

t0 = time.time()
res = {"ok": False, "steps": [], "isaac_root": os.environ.get("ISAAC_ROOT"), "bridge": os.environ.get("ISAAC_RADEON_BRIDGE_ROOT"),
       "physics": args.physics, "experience": args.experience or "(default)"}


def step(name, **info):
    res["steps"].append(dict(step=name, t=round(time.time() - t0, 1), **info))
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    print(f"[load {time.time() - t0:6.1f}s] {name} {json.dumps(info, default=str)[:400]}", flush=True)


step("python", version=sys.version.split()[0], zluda_disabled=os.environ.get("ISAAC_RADEON_DISABLE_ZLUDA", "0"),
     vk_driver_files=os.environ.get("VK_DRIVER_FILES", ""))

from isaacsim import SimulationApp

cfg = {"headless": True, "disable_viewport_updates": True, "extra_args": list(args.kit_arg)}
app = SimulationApp(cfg, experience=args.experience) if args.experience else SimulationApp(cfg)
step("app-started", patched_by_bridge=bool(os.environ.get("ISAAC_RADEON_BRIDGE_ROOT")))

import carb, omni.kit.app

kit = omni.kit.app.get_app()
settings = carb.settings.get_settings()
step("kit", build=kit.get_build_version(), app_version=settings.get("/app/version"), app_name=settings.get("/app/name"),
     renderer=settings.get("/renderer/enabled"), rendermode=settings.get("/pxr/rendermode"),
     active_renderer=settings.get("/renderer/active"))

mgr = kit.get_extension_manager()
enabled = sorted(e["id"] for e in mgr.get_extensions() if e.get("enabled"))
want = ("omni.physx-", "omni.physx.gpu-", "omni.physx.tensors-", "omni.physx.fabric-", "omni.usd.libs-", "omni.hydra.pxr-",
        "omni.hydra.rtx-", "omni.kit.viewport.pxr-", "omni.kit.compatibility_mode-", "omni.warp.core-", "omni.warp-",
        "omni.replicator.core-", "isaacsim.core.simulation_manager-", "isaacsim.simulation_app-", "isaacsim.core.version-",
        "isaac.radeon.", "omni.rtx.spg-", "omni.kit.renderer.core-")
step("extensions", enabled=len(enabled), key={w: [e for e in enabled if e.startswith(w)] for w in want})

from pxr import Gf, Usd, UsdGeom, UsdPhysics

step("usd", version=".".join(str(v) for v in Usd.GetVersion()))

try:
    from isaacsim.core.version import get_version
    step("isaac-version", version=get_version()[0])
except Exception as exc:  # noqa: BLE001
    step("isaac-version", error=repr(exc))

try:
    import warp as wp
    wp.init()
    step("warp", version=wp.config.version, devices=[str(d) for d in wp.get_devices()], cuda=bool(wp.is_cuda_available()))
except Exception as exc:  # noqa: BLE001
    step("warp", error=repr(exc))

if args.physics != "none":
    import omni.timeline, omni.usd
    from pxr import PhysxSchema

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    gpu = args.physics == "gpu"
    px.CreateEnableGPUDynamicsAttr(gpu)
    px.CreateBroadphaseTypeAttr("GPU" if gpu else "MBP")
    if not gpu:
        settings.set("/physics/cudaDevice", -1)
    ground = UsdGeom.Cube.Define(stage, "/World/ground")
    ground.CreateSizeAttr(1.0)
    UsdGeom.Xformable(ground).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.5))
    UsdGeom.Xformable(ground).AddScaleOp().Set(Gf.Vec3f(10, 10, 1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    box = UsdGeom.Cube.Define(stage, "/World/box")
    box.CreateSizeAttr(1.0)
    UsdGeom.Xformable(box).AddTranslateOp().Set(Gf.Vec3d(0, 0, 2.0))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
    UsdPhysics.MassAPI.Apply(box.GetPrim()).CreateMassAttr(1.0)
    for _ in range(3):
        app.update()
    step("stage-built", prims=len(list(stage.Traverse())))

    import omni.physx

    physx = omni.physx.get_physx_interface()
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    t_sim = time.time()
    for _ in range(args.steps):
        app.update()
    wall = time.time() - t_sim
    z = None
    try:
        z = float(physx.get_rigidbody_transformation("/World/box")["position"][2])
    except Exception:  # noqa: BLE001
        pass
    if z is None:
        z = float(UsdGeom.Xformable(box).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2])
    timeline.stop()
    landed = 0.45 <= z <= 0.56
    step("physics", box_z=round(z, 4), landed=landed, updates=args.steps, seconds=round(wall, 2),
         gpu_dynamics=gpu, cuda_device=settings.get("/physics/cudaDevice"))
    res["ok"] = landed
else:
    res["ok"] = True

step("done", ok=res["ok"])
print("LOAD_OK" if res["ok"] else "LOAD_FAILED", flush=True)
sys.stdout.flush()
try:
    app.close()
finally:
    os._exit(0 if res["ok"] else 1)
