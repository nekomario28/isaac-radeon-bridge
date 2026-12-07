#!/usr/bin/env python3
import asyncio
import json

import omni.kit.app
import omni.usd


async def main():
    app = omni.kit.app.get_app()
    manager = app.get_extension_manager()
    out = {
        "extension_enabled": bool(manager.is_extension_enabled("isaac.radeon.ros2.cpu")),
        "physics_stepped": False,
        "simulation_time_advanced": False,
    }
    simulation_manager = None

    try:
        created, err = await omni.usd.get_context().new_stage_async()
        if not created:
            raise RuntimeError(f"failed to create stage: {err}")

        from pxr import Gf, UsdPhysics
        from isaacsim.core.simulation_manager import SimulationManager

        stage = omni.usd.get_context().get_stage()
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(9.81)

        simulation_manager = SimulationManager
        SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")
        SimulationManager.initialize_physics()
        # Keep the acceptance probe representative of an interactive session:
        # DDS discovery needs a short wall-clock window before the finite step burst.
        await asyncio.sleep(2.0)
        step_start = int(SimulationManager.get_num_physics_steps())
        time_start = float(SimulationManager.get_simulation_time())
        SimulationManager.step(steps=90, update_fabric=False)
        step_end = int(SimulationManager.get_num_physics_steps())
        time_end = float(SimulationManager.get_simulation_time())
        out["simulation_steps"] = step_end - step_start
        out["simulation_time_start"] = time_start
        out["simulation_time_end"] = time_end
        out["physics_stepped"] = step_end > step_start
        out["simulation_time_advanced"] = time_end > time_start

        for _ in range(10):
            await app.next_update_async()
    except Exception as exc:
        out["exception"] = f"{type(exc).__name__}: {exc}"
    finally:
        if simulation_manager is not None:
            try:
                simulation_manager.invalidate_physics()
            except Exception as exc:
                out["simulation_stop_error"] = f"{type(exc).__name__}: {exc}"
        out["probe_ready"] = all(
            (out["extension_enabled"], out["physics_stepped"], out["simulation_time_advanced"])
        )
        print("RADEON_ROS2_CLOCK_PROBE=" + json.dumps(out, sort_keys=True))
        app.post_uncancellable_quit(0 if out["probe_ready"] else 3)


asyncio.ensure_future(main())
