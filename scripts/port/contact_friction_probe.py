"""Does this Isaac Sim's PhysX tensor API report friction contact forces, and are they right?

A 1 kg box slides on the ground (friction coefficient 0.5). The contact view should report a normal force
of about m*g = 9.81 N and, on Isaac Sim 6.2 or later, a friction force of about mu*m*g = 4.9 N opposing
the motion. Isaac Sim 6.0.1 has no aggregate friction call, 6.2 adds get_net_friction_contact_forces.

    python.sh contact_friction_probe.py --out OUT.json [--physics cpu|gpu]

--physics cpu needs no GPU. --physics gpu uses GPU PhysX through ZLUDA and the warp tensor frontend.
"""
import argparse, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--physics", choices=["cpu", "gpu"], default="cpu")
ap.add_argument("--kit-arg", action="append", default=[])
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "disable_viewport_updates": True, "extra_args": list(args.kit_arg)})

import carb, numpy as np, omni.timeline, omni.usd
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

res = {"physics": args.physics, "isaac_root": os.environ.get("ISAAC_ROOT"), "ok": False}
settings = carb.settings.get_settings()
gpu = args.physics == "gpu"
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
px.CreateEnableGPUDynamicsAttr(gpu)
px.CreateBroadphaseTypeAttr("GPU" if gpu else "MBP")
if gpu:
    settings.set("/physics/suppressReadback", True)
else:
    settings.set("/physics/cudaDevice", -1)

mat = UsdShade.Material.Define(stage, "/World/mat")
pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
pm.CreateStaticFrictionAttr(0.5); pm.CreateDynamicFrictionAttr(0.5); pm.CreateRestitutionAttr(0.0)


def box(path, size, pos, dynamic):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    if dynamic:
        rb = UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        rb.CreateVelocityAttr(Gf.Vec3f(10.0, 0, 0))         # sliding along +x; still sliding when the samples end (it stops after 2 s)
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(1.0)
        PhysxSchema.PhysxContactReportAPI.Apply(cube.GetPrim()).CreateThresholdAttr(0.0)
    return cube


box("/World/ground", (20, 20, 1), (0, 0, -0.5), False)
box("/World/box", (0.2, 0.2, 0.2), (0, 0, 0.1), True)
for _ in range(2):
    app.update()

timeline = omni.timeline.get_timeline_interface()
timeline.play()
app.update()

import omni.physics.tensors as tensors

from pxr import UsdUtils

stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
frontend = "warp" if gpu else "numpy"
try:
    sim_view = tensors.create_simulation_view(frontend, stage_id=stage_id)
except Exception:  # noqa: BLE001  (the numpy frontend is not offered by every build)
    frontend = "warp"
    sim_view = tensors.create_simulation_view(frontend, stage_id=stage_id)
sim_view.set_subspace_roots("/")
view = sim_view.create_rigid_contact_view("/World/box", filter_patterns=["/World/ground"], max_contact_data_count=16)
res["frontend"] = frontend
res["friction_methods"] = sorted(m for m in dir(view) if "friction" in m.lower())
res["has_net_friction"] = hasattr(view, "get_net_friction_contact_forces")
dt = float(settings.get("/app/player/targetRunLoopFrequency") or 60.0)
dt = 1.0 / 60.0


def to_np(a):
    return np.asarray(a.numpy() if hasattr(a, "numpy") else a, dtype=np.float64).reshape(-1, 3)


normal, friction = [], []
for i in range(40):
    app.update()
    if i < 10:
        continue  # let the box settle onto the ground
    normal.append(to_np(view.get_net_contact_forces(dt))[0])
    if res["has_net_friction"]:
        friction.append(to_np(view.get_net_friction_contact_forces(dt))[0])
timeline.stop()

n = np.median(normal, axis=0)
res["net_contact_force_N"] = [round(float(v), 3) for v in n]
if friction:
    f = np.median(friction, axis=0)
    res["net_friction_force_N"] = [round(float(v), 3) for v in f]
    res["friction_over_normal"] = round(float(np.linalg.norm(f[:2]) / max(abs(n[2]), 1e-9)), 3)
    # total force may or may not include friction depending on the version; the friction call must oppose +x motion
    res["expected_friction_N"] = round(0.5 * 9.81, 3)
    res["ok"] = bool(f[0] < 0 and abs(abs(f[0]) - 0.5 * 9.81) < 0.3 and abs(n[2] - 9.81) < 0.3)
    verdict = "FRICTION_OK" if res["ok"] else "FRICTION_WRONG"
else:
    verdict = "FRICTION_NOT_AVAILABLE"
json.dump(res, open(args.out, "w"), indent=1)
print(verdict, json.dumps(res), flush=True)
try:
    app.close()
finally:
    os._exit(0 if (res["ok"] or not res["has_net_friction"]) else 1)
