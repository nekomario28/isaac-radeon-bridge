#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT GPU-PhysX runtime verification for convexHull meshes and PBD fluid particles.

Specifically exercises the PhysX GPU narrowphase/convex and `PxPBDParticleSystem` (`ps_*`)
kernel families compiled through the ZLUDA PTX `.callprototype` devirtualizer.
"""

from __future__ import annotations

import json
import math
import sys
import traceback
import numpy as np

from isaacsim import SimulationApp


def _create_octahedron_mesh(stage, path: str, radius: float, translate: tuple[float, float, float]):
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    r = float(radius)
    pts = [
        Gf.Vec3f(0.0, 0.0, r),
        Gf.Vec3f(r, 0.0, 0.0),
        Gf.Vec3f(0.0, r, 0.0),
        Gf.Vec3f(-r, 0.0, 0.0),
        Gf.Vec3f(0.0, -r, 0.0),
        Gf.Vec3f(0.0, 0.0, -r),
    ]
    faces = [
        (0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1),
        (5, 2, 1), (5, 3, 2), (5, 4, 3), (5, 1, 4),
    ]
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([i for f in faces for i in f]))

    xf = UsdGeom.Xformable(mesh.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*translate))

    UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim())
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    mc = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    mc.CreateApproximationAttr().Set("convexHull")
    return mesh.GetPrim()


def main() -> int:
    app = SimulationApp({"headless": True})
    try:
        import omni.physx
        import omni.timeline
        import omni.usd
        from omni.physx.scripts import particleUtils, physicsUtils
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

        # Configure GPU-PhysX scene explicitly on device 0 (RX 7800 XT via ZLUDA)
        scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)
        px_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        px_scene.CreateEnableGPUDynamicsAttr(True)
        px_scene.CreateBroadphaseTypeAttr("GPU")
        px_scene.CreateSolverTypeAttr("TGS")

        # Ground plane at z = 0
        physicsUtils.add_ground_plane(stage, "/World/GroundPlane", "Z", 25.0, Gf.Vec3f(0.0), Gf.Vec3f(0.5))

        # 1. Two dynamic convex-hull octahedra colliding with each other and the ground
        hull_a = _create_octahedron_mesh(stage, "/World/ConvexHullA", radius=0.35, translate=(-1.5, 0.0, 1.2))
        hull_b = _create_octahedron_mesh(stage, "/World/ConvexHullB", radius=0.35, translate=(-1.42, 0.05, 2.3))

        # 2. GPU PxPBDParticleSystem fluid block (6x6x6 = 216 particles) at x = +1.5, z = 1.2..1.9
        ps_path = Sdf.Path("/World/ParticleSystem")
        particle_contact_offset = 0.05
        fluid_rest_offset = 0.6 * particle_contact_offset
        particleUtils.add_physx_particle_system(
            stage=stage,
            particle_system_path=ps_path,
            contact_offset=particle_contact_offset,
            rest_offset=fluid_rest_offset,
            particle_contact_offset=particle_contact_offset,
            solid_rest_offset=fluid_rest_offset,
            fluid_rest_offset=fluid_rest_offset,
            solver_position_iterations=4,
            simulation_owner=scene.GetPath(),
        )
        mat_path = Sdf.Path("/World/PBDMaterial")
        particleUtils.add_pbd_particle_material(
            stage,
            mat_path,
            friction=0.1,
            damping=0.05,
            viscosity=0.02,
            cohesion=0.01,
            surface_tension=0.005,
        )
        physicsUtils.add_physics_material_to_prim(stage, stage.GetPrimAtPath(ps_path), mat_path)

        spacing = 2.0 * fluid_rest_offset * 1.15
        positions, velocities = particleUtils.create_particles_grid(
            Gf.Vec3f(1.5, 0.0, 1.2),
            spacing,
            6,
            6,
            6,
        )
        pset_path = Sdf.Path("/World/FluidParticles")
        pset_prim = particleUtils.add_physx_particleset_points(
            stage,
            pset_path,
            positions,
            velocities,
            [particle_contact_offset] * len(positions),
            ps_path,
            self_collision=True,
            fluid=True,
            particle_group=0,
            particle_mass=0.02,
            density=0.0,
        )

        pts_init = np.array([[p[0], p[1], p[2]] for p in positions], dtype=np.float64)
        p_mean_z_before = float(np.mean(pts_init[:, 2]))
        p_xy_std_before = float(np.std(pts_init[:, :2]))

        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        for _ in range(90):
            app.update()

        # Read post-simulation convex hull world positions
        xcache = UsdGeom.XformCache()
        pos_a = xcache.GetLocalToWorldTransform(hull_a).ExtractTranslation()
        pos_b = xcache.GetLocalToWorldTransform(hull_b).ExtractTranslation()
        hull_a_xyz = [round(float(pos_a[i]), 4) for i in range(3)]
        hull_b_xyz = [round(float(pos_b[i]), 4) for i in range(3)]

        # Read post-simulation GPU PBD particle positions
        pts_attr = UsdGeom.Points(pset_prim).GetPointsAttr().Get()
        pts_after = np.array([[p[0], p[1], p[2]] for p in pts_attr], dtype=np.float64)
        p_finite = bool(np.isfinite(pts_after).all())
        p_mean_z_after = float(np.mean(pts_after[:, 2])) if p_finite else float("nan")
        p_min_z_after = float(np.min(pts_after[:, 2])) if p_finite else float("nan")
        p_xy_std_after = float(np.std(pts_after[:, :2])) if p_finite else float("nan")

        timeline.stop()

        convex_finite = all(math.isfinite(v) for v in hull_a_xyz + hull_b_xyz)
        convex_fell_and_supported = bool(
            convex_finite
            and hull_a_xyz[2] < 0.7 and hull_a_xyz[2] > -0.1
            and hull_b_xyz[2] < 1.5 and hull_b_xyz[2] > -0.1
            and (abs(hull_b_xyz[0] - (-1.42)) > 0.02 or abs(hull_a_xyz[0] - (-1.5)) > 0.02)
        )
        particles_fell_and_spread = bool(
            p_finite
            and len(pts_after) == 216
            and p_mean_z_after < p_mean_z_before - 0.5
            and p_min_z_after > -0.25
            and p_xy_std_after > p_xy_std_before * 1.15
        )

        result = {
            "gpu_dynamics_enabled": True,
            "convex_hull_a_xyz": hull_a_xyz,
            "convex_hull_b_xyz": hull_b_xyz,
            "convex_hull_ok": convex_fell_and_supported,
            "particle_count": int(len(pts_after)),
            "particle_finite": p_finite,
            "particle_mean_z_before": round(p_mean_z_before, 4),
            "particle_mean_z_after": round(p_mean_z_after, 4) if p_finite else None,
            "particle_min_z_after": round(p_min_z_after, 4) if p_finite else None,
            "particle_xy_std_before": round(p_xy_std_before, 4),
            "particle_xy_std_after": round(p_xy_std_after, 4) if p_finite else None,
            "particles_ok": particles_fell_and_spread,
            "all_pass": bool(convex_fell_and_supported and particles_fell_and_spread),
        }
        print("ZLUDA_PHYSX_CONVEX_AND_PARTICLES=" + json.dumps(result, sort_keys=True), flush=True)
        return 0 if result["all_pass"] else 1
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return 1
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
