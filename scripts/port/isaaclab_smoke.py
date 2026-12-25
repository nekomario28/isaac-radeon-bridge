"""Isaac Lab 3.0 on Isaac Sim through the bridge: start with AppLauncher and drop a rigid body with isaaclab_physx.

    python.sh isaaclab_smoke.py --out OUT.json --experience FILE.kit [--physics cpu|gpu]

--physics cpu needs no GPU (Isaac Lab device "cpu"). --physics gpu is the real path: GPU PhysX through ZLUDA.
Needs the Isaac Lab sources, Warp and PyTorch on PYTHONPATH (see README.md in this folder).
Without a CUDA device the run ends at Isaac Lab's first pinned host-memory allocation (LOAD_NEEDS_CUDA):
the launcher, the imports and the simulation context are then verified, the asset buffers are not.
"""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--physics", choices=["cpu", "gpu"], default="cpu")
ap.add_argument("--experience", required=True, help="the Isaac Lab app file (.kit) to start")
ap.add_argument("--kit-arg", action="append", default=[])
args, _ = ap.parse_known_args()
t0 = time.time()
res = {"ok": False, "steps": [], "physics": args.physics, "isaac_root": os.environ.get("ISAAC_ROOT"), "experience": args.experience}


def step(name, **info):
    res["steps"].append(dict(step=name, t=round(time.time() - t0, 1), **info))
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    print(f"[load {time.time() - t0:6.1f}s] {name} {json.dumps(info, default=str)[:500]}", flush=True)


code = 1
try:
    from isaaclab.app import AppLauncher

    device = "cpu" if args.physics == "cpu" else "cuda:0"
    launcher = AppLauncher(headless=True, device=device, experience=args.experience, kit_args=" ".join(args.kit_arg))
    app = launcher.app
    step("app-started", device=device)

    import numpy as np, torch
    import isaaclab, isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sim import SimulationCfg, SimulationContext

    step("imports", torch=torch.__version__, torch_file=os.path.dirname(torch.__file__), isaaclab=getattr(isaaclab, "__version__", "?"),
         rigid_object_class=f"{RigidObject.__module__}.{RigidObject.__name__}")

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, device=device))
    step("simulation-context", physics_backend=type(getattr(sim, "physics_manager", sim)).__name__)

    ground = sim_utils.CuboidCfg(size=(4.0, 4.0, 0.2), collision_props=sim_utils.CollisionPropertiesCfg())
    ground.func("/World/ground", ground, translation=(0.0, 0.0, -0.1))
    cube_cfg = RigidObjectCfg(
        prim_path="/World/cube",
        spawn=sim_utils.CuboidCfg(size=(0.2, 0.2, 0.2), rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                                  mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                                  collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
    )
    cube = RigidObject(cube_cfg)
    sim.reset()
    step("scene-reset", cube_instances=int(cube.num_instances))

    dt = sim.get_physics_dt()
    t_sim = time.time()
    for _ in range(240):  # 2 s
        sim.step(render=False)
        cube.update(dt)
    pos = cube.data.root_link_pos_w
    pos = np.asarray(pos.torch.detach().cpu() if hasattr(pos, "torch") else pos).reshape(-1, 3)
    z = float(pos[0, 2])
    landed = 0.09 <= z <= 0.11
    step("physics", cube_z=round(z, 4), landed=landed, steps=240, seconds=round(time.time() - t_sim, 2))
    res["ok"] = landed
    code = 0 if landed else 1
except Exception as exc:  # noqa: BLE001
    step("exception", error=repr(exc), traceback=traceback.format_exc()[-1800:])
    if args.physics == "cpu" and "Failed to allocate" in repr(exc) and "pinned=True" in traceback.format_exc():
        res["stopped_at"] = "pinned host memory needs a CUDA device"
        json.dump(res, open(args.out, "w"), indent=1, default=str)
print("LOAD_OK" if res["ok"] else ("LOAD_NEEDS_CUDA" if res.get("stopped_at") else "LOAD_FAILED"), flush=True)
sys.stdout.flush()
os._exit(code)
