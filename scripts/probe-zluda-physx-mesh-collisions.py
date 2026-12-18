#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live GPU-PhysX 5 mesh-to-mesh collision verification probe under ZLUDA.

Tests five non-convex torus mesh collision combinations in isolated subprocesses:
  1. dynamic convexHull vs static triangleMesh (none)
  2. dynamic convexDecomposition vs dynamic convexDecomposition
  3. dynamic convexDecomposition vs static triangleMesh (none)
  4. dynamic sdf vs static sdf
  5. dynamic sdf vs dynamic sdf
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys


def _make_torus(major_r: float = 0.25, minor_r: float = 0.08, seg_u: int = 20, seg_v: int = 12):
    pts = []
    for i in range(seg_u):
        u = 2.0 * math.pi * i / seg_u
        cu, su = math.cos(u), math.sin(u)
        for j in range(seg_v):
            v = 2.0 * math.pi * j / seg_v
            cv, sv = math.cos(v), math.sin(v)
            r = major_r + minor_r * cv
            pts.append((r * cu, r * su, minor_r * sv))
    indices = []
    counts = []
    for i in range(seg_u):
        ni = (i + 1) % seg_u
        for j in range(seg_v):
            nj = (j + 1) % seg_v
            a = i * seg_v + j
            b = ni * seg_v + j
            c = ni * seg_v + nj
            d = i * seg_v + nj
            indices.extend([a, b, c, a, c, d])
            counts.extend([3, 3])
    return pts, counts, indices


def _add_torus(stage, path: str, pos: tuple[float, float, float], approx: str, dynamic: bool, sdf_res: int = 64):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

    pts, counts, indices = _make_torus()
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    xf = UsdGeom.Xformable(mesh.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if dynamic:
        UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim())
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    mc = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    mc.CreateApproximationAttr().Set(approx)
    if approx == "sdf":
        sdf_api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(mesh.GetPrim())
        sdf_api.CreateSdfResolutionAttr().Set(sdf_res)
    return mesh.GetPrim()


def _run_case(mode: str) -> int:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        import omni.timeline
        import omni.usd
        from omni.physx.scripts import physicsUtils
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

        scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)
        px_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        px_scene.CreateEnableGPUDynamicsAttr(True)
        px_scene.CreateBroadphaseTypeAttr("GPU")
        px_scene.CreateSolverTypeAttr("TGS")

        physicsUtils.add_ground_plane(stage, "/World/GroundPlane", "Z", 25.0, Gf.Vec3f(0.0), Gf.Vec3f(0.5))

        if mode == "convexHull_vs_trimesh":
            bottom = _add_torus(stage, "/World/StaticMesh", (0.0, 0.0, 0.20), "none", dynamic=False)
            top = _add_torus(stage, "/World/DynMesh", (0.04, 0.02, 0.70), "convexHull", dynamic=True)
        elif mode == "convexDecomp_vs_convexDecomp":
            bottom = _add_torus(stage, "/World/BottomMesh", (0.0, 0.0, 0.14), "convexDecomposition", dynamic=True)
            top = _add_torus(stage, "/World/TopMesh", (0.04, 0.02, 0.65), "convexDecomposition", dynamic=True)
        elif mode == "convexDecomp_vs_trimesh":
            bottom = _add_torus(stage, "/World/StaticMesh", (0.0, 0.0, 0.20), "none", dynamic=False)
            top = _add_torus(stage, "/World/DynMesh", (0.04, 0.02, 0.70), "convexDecomposition", dynamic=True)
        elif mode == "sdf_dyn_vs_static":
            bottom = _add_torus(stage, "/World/StaticMesh", (0.0, 0.0, 0.20), "sdf", dynamic=False)
            top = _add_torus(stage, "/World/DynMesh", (0.04, 0.02, 0.70), "sdf", dynamic=True)
        elif mode == "sdf_dyn_vs_dyn":
            bottom = _add_torus(stage, "/World/BottomMesh", (0.0, 0.0, 0.14), "sdf", dynamic=True)
            top = _add_torus(stage, "/World/TopMesh", (0.04, 0.02, 0.65), "sdf", dynamic=True)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        for _ in range(90):
            app.update()
        timeline.stop()

        def _pos(prim):
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
            t = xf.ExtractTranslation()
            return [round(float(t[0]), 4), round(float(t[1]), 4), round(float(t[2]), 4)]

        p_bot = _pos(bottom)
        p_top = _pos(top)
        # Verify top landed above ground and near/above bottom torus (did not fall through floor or explode)
        ok = (
            all(math.isfinite(v) for v in p_bot + p_top)
            and 0.04 <= p_top[2] <= 0.65
            and p_top[2] > p_bot[2] + 0.05
        )
        print(
            "PHYSX_MESH_CASE="
            + json.dumps({"mode": mode, "bottom_pos": p_bot, "top_pos": p_top, "pass": ok}, sort_keys=True),
            flush=True,
        )
        return 0 if ok else 1
    finally:
        app.close()


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--case":
        return _run_case(sys.argv[2])

    cases = [
        "convexHull_vs_trimesh",
        "convexDecomp_vs_convexDecomp",
        "convexDecomp_vs_trimesh",
        "sdf_dyn_vs_static",
        "sdf_dyn_vs_dyn",
    ]
    results = {}
    all_ok = True
    for mode in cases:
        proc = subprocess.run(
            [sys.executable, __file__, "--case", mode],
            capture_output=True,
            text=True,
            timeout=180,
            env=os.environ.copy(),
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        overflow = "Contact buffer overflow" in combined or "Memory access fault" in combined
        parsed = None
        for line in combined.splitlines():
            if line.startswith("PHYSX_MESH_CASE="):
                parsed = json.loads(line.split("=", 1)[1])
        passed = (proc.returncode == 0) and (not overflow) and bool(parsed and parsed.get("pass"))
        results[mode] = {
            "pass": passed,
            "returncode": proc.returncode,
            "overflow_or_fault": overflow,
            "data": parsed,
        }
        if not passed:
            all_ok = False
            tail = "\n".join(combined.splitlines()[-15:])
            results[mode]["tail"] = tail
        print(f"[{mode}] pass={passed} rc={proc.returncode} overflow_or_fault={overflow} data={parsed}", flush=True)

    print("PHYSX_MESH_SUITE=" + json.dumps({"all_pass": all_ok, "cases": results}, sort_keys=True), flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
