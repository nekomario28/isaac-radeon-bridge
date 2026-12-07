#!/usr/bin/env python3
"""Real-Time Isaac Sim 6.0.1 + AMD Radeon Interactive Showcase Demo.

Runs three live GPU Newton 1.2.1 solvers (Warp 1.16.0 + ZLUDA on cuda:0) in one unified
USD scene rendered by Hydra Storm + native 2048x2048 dynamic shadow maps on RX 7800 XT:
  - Left   (x = -2.1): 2-link articulated robot arm (SolverFeatherstone) tracking smooth joint targets
  - Center (x =  0.0): 16x16 crimson silk cloth mesh (SolverVBD) draping over a satin gold sphere
  - Right  (x = +2.1): 768-particle cyan fluid column dam-break (SolverImplicitMPM, eager loop)
  - Stage             : UV checkerboard floor, tangent-space normal-mapped back wall,
                        studio DomeLight IBL, and shadow-casting DistantLight (UsdLux.ShadowAPI)

Usage:
  Interactive GUI (default):
    ./scripts/run-radeon-showcase-demo.sh

  Headless verification + multi-frame 1280x720 PNG capture:
    ISAAC_RADEON_DEMO_CAPTURE_DIR=/tmp/demo-frames ./scripts/run-radeon-showcase-demo.sh --no-window
"""

from __future__ import annotations

import asyncio
import binascii
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Ensure bundled Newton 1.2.1 + cached Warp 1.16.0 are importable inside Kit's Python 3.12 runtime
_ISAAC_ROOT = Path(os.environ.get("ISAAC_ROOT", Path.home() / "isaacsim"))
for _cand in sorted(_ISAAC_ROOT.glob("exts/isaacsim.pip.newton*/pip_prebundle")):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
for _cand in sorted((Path.home() / ".local/share/ov/data/exts/v2").glob("omni.warp.core-*")):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import carb
import numpy as np
import omni.kit.app
import omni.usd
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport, next_viewport_frame_async
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

from experiments.sensory_lite.png_lite import _CHANNELS, _unfilter, inspect_png


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", binascii.crc32(kind + payload) & 0xFFFFFFFF)
    )


def write_rgb_png(path: Path, width: int, height: int, pixel_fn) -> None:
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend(pixel_fn(x, y))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def encode_normal(x: float, y: float, z: float) -> tuple[int, int, int]:
    length = math.sqrt(x * x + y * y + z * z)
    nx, ny, nz = x / length, y / length, z / length
    return (
        max(0, min(255, int(round((nx * 0.5 + 0.5) * 255.0)))),
        max(0, min(255, int(round((ny * 0.5 + 0.5) * 255.0)))),
        max(0, min(255, int(round((nz * 0.5 + 0.5) * 255.0)))),
    )


def generate_demo_textures(tex_dir: Path) -> dict[str, Path]:
    checker_path = tex_dir / "demo_floor_checker.png"
    dome_path = tex_dir / "demo_studio_dome.png"
    normal_path = tex_dir / "demo_wall_normal.png"

    def checker(x: int, y: int) -> tuple[int, int, int]:
        tx, ty = (x * 8) // 256, (y * 8) // 256
        return (224, 222, 216) if (tx + ty) % 2 == 0 else (186, 192, 204)

    def studio_dome(x: int, y: int) -> tuple[int, int, int]:
        v = y / 127.0
        u = x / 255.0
        if v < 0.5:
            t = v / 0.5
            r = int(118 + 108 * t)
            g = int(158 + 78 * t)
            b = int(226 + 24 * t)
            du = min(abs(u - 0.35), 1.0 - abs(u - 0.35))
            dv = abs(v - 0.22)
            glow = math.exp(-(du * du / 0.018 + dv * dv / 0.012))
            return (min(255, int(r + 115 * glow)), min(255, int(g + 102 * glow)), min(255, int(b + 78 * glow)))
        t = (v - 0.5) / 0.5
        return (int(148 - 66 * t), int(144 - 64 * t), int(140 - 60 * t))

    dirs = (
        encode_normal(0.45, 0.08, 0.89),
        encode_normal(-0.45, 0.08, 0.89),
        encode_normal(0.08, 0.45, 0.89),
        encode_normal(0.08, -0.45, 0.89),
    )

    def wall_normal(x: int, y: int) -> tuple[int, int, int]:
        bx, by = min(7, (x * 8) // 128), min(7, (y * 8) // 128)
        return dirs[(bx + by) % 4]

    write_rgb_png(checker_path, 256, 256, checker)
    write_rgb_png(dome_path, 256, 128, studio_dome)
    write_rgb_png(normal_path, 128, 128, wall_normal)
    return {"checker": checker_path, "dome": dome_path, "normal": normal_path}


def bind_pbr(
    stage,
    prim,
    mat_path: str,
    color: Gf.Vec3f,
    roughness: float,
    metallic: float = 0.0,
    diffuse_tex: Path | None = None,
    normal_tex: Path | None = None,
) -> None:
    mat = UsdShade.Material.Define(stage, mat_path)
    surf = UsdShade.Shader.Define(stage, mat_path + "/PreviewSurface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    st_reader = None
    if diffuse_tex is not None or normal_tex is not None:
        st_reader = UsdShade.Shader.Define(stage, mat_path + "/STReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    if diffuse_tex is not None:
        tex = UsdShade.Shader.Define(stage, mat_path + "/DiffuseTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(diffuse_tex))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    if normal_tex is not None:
        ntex = UsdShade.Shader.Define(stage, mat_path + "/NormalTex")
        ntex.CreateIdAttr("UsdUVTexture")
        ntex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(normal_tex))
        ntex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        ntex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        ntex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        ntex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        ntex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        ntex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        ntex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(ntex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def zup_to_yup_vec3(p: np.ndarray) -> np.ndarray:
    """Convert Newton Z-up (x, y, z) coordinates to USD Y-up (x, z, -y)."""
    out = np.empty_like(p)
    out[..., 0] = p[..., 0]
    out[..., 1] = p[..., 2]
    out[..., 2] = -p[..., 1]
    return out


class RadeonMultiPhysicsWorld:
    """Holds three live Newton 1.2.1 GPU solvers on cuda:0 (robot arm, cloth, fluid)."""

    def __init__(self) -> None:
        import newton
        import warp as wp

        self.newton = newton
        self.wp = wp
        if hasattr(wp.config, "log_level") and hasattr(wp, "LOG_WARNING"):
            wp.config.log_level = wp.LOG_WARNING
        wp.init()
        self.device_name = str(wp.get_device("cuda:0").name)

        # --- 1. 2-link articulated robot arm (SolverFeatherstone) ---
        rb = newton.ModelBuilder()
        rb.add_ground_plane()
        self.robot_base_x = -2.15
        self.robot_base_z = 0.55
        self.link1_len = 0.85
        self.link2_len = 0.72

        l1 = rb.add_link(xform=wp.transform(wp.vec3(self.robot_base_x, 0.0, self.robot_base_z + self.link1_len * 0.5), wp.quat_identity()))
        rb.add_shape_capsule(l1, radius=0.08, half_height=self.link1_len * 0.5)
        j1 = rb.add_joint_revolute(
            parent=-1,
            child=l1,
            parent_xform=wp.transform(wp.vec3(self.robot_base_x, 0.0, self.robot_base_z), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -self.link1_len * 0.5), wp.quat_identity()),
            axis=wp.vec3(0.0, 1.0, 0.0),
            target_pos=0.0,
            target_ke=140.0,
            target_kd=18.0,
            actuator_mode=newton.JointTargetMode.POSITION,
        )

        l2 = rb.add_link(xform=wp.transform(wp.vec3(self.robot_base_x, 0.0, self.robot_base_z + self.link1_len + self.link2_len * 0.5), wp.quat_identity()))
        rb.add_shape_capsule(l2, radius=0.065, half_height=self.link2_len * 0.5)
        j2 = rb.add_joint_revolute(
            parent=l1,
            child=l2,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, self.link1_len * 0.5), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -self.link2_len * 0.5), wp.quat_identity()),
            axis=wp.vec3(0.0, 1.0, 0.0),
            target_pos=0.0,
            target_ke=90.0,
            target_kd=12.0,
            actuator_mode=newton.JointTargetMode.POSITION,
        )
        rb.add_articulation([j1, j2])
        self.robot_model = rb.finalize(device="cuda:0")
        self.robot_solver = newton.solvers.SolverFeatherstone(self.robot_model)
        self.robot_s0 = self.robot_model.state()
        self.robot_s1 = self.robot_model.state()
        self.robot_ctrl = self.robot_model.control()

        # --- 2. 16x16 Cloth draping over gold sphere (SolverVBD) ---
        cb = newton.ModelBuilder()
        cb.add_ground_plane()
        self.sphere_r = 0.52
        self.sphere_z = 0.52
        cb.add_shape_sphere(
            body=-1,
            xform=wp.transform(wp.vec3(0.0, 0.0, self.sphere_z), wp.quat_identity()),
            radius=self.sphere_r,
        )
        self.cloth_dim = 16
        self.cloth_cell = 0.095
        half_w = 0.5 * self.cloth_dim * self.cloth_cell
        cb.add_cloth_grid(
            pos=wp.vec3(-half_w, -half_w, self.sphere_z + self.sphere_r + 0.34),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=self.cloth_dim,
            dim_y=self.cloth_dim,
            cell_x=self.cloth_cell,
            cell_y=self.cloth_cell,
            mass=0.04,
            tri_ke=1.0e3,
            tri_ka=1.0e3,
            tri_kd=2.0e-1,
            edge_ke=8.0e-2,
            edge_kd=2.0e-3,
        )
        cb.color()
        self.cloth_model = cb.finalize(device="cuda:0")
        self.cloth_solver = newton.solvers.SolverVBD(self.cloth_model, iterations=8)
        self.cloth_s0 = self.cloth_model.state()
        self.cloth_s1 = self.cloth_model.state()
        self.cloth_ctrl = self.cloth_model.control()
        self.cloth_init_q = self.cloth_s0.particle_q.numpy().copy()

        # --- 3. 768-particle Fluid Dam-Break (SolverImplicitMPM eager loop) ---
        fb = newton.ModelBuilder()
        newton.solvers.SolverImplicitMPM.register_custom_attributes(fb)
        fb.add_ground_plane()
        self.fluid_x = 2.05
        fb.add_particle_grid(
            pos=wp.vec3(self.fluid_x - 0.22, -0.22, 0.14),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=8,
            dim_y=8,
            dim_z=12,
            cell_x=0.06,
            cell_y=0.06,
            cell_z=0.06,
            mass=0.025,
            jitter=0.006,
            radius_mean=0.032,
        )
        self.fluid_model = fb.finalize(device="cuda:0")
        if hasattr(self.fluid_model, "mpm"):
            if hasattr(self.fluid_model.mpm, "yield_stress"):
                self.fluid_model.mpm.yield_stress.fill_(0.0)
            if hasattr(self.fluid_model.mpm, "friction"):
                self.fluid_model.mpm.friction.fill_(0.0)
            if hasattr(self.fluid_model.mpm, "young_modulus"):
                self.fluid_model.mpm.young_modulus.fill_(1.2e4)
            if hasattr(self.fluid_model.mpm, "poisson_ratio"):
                self.fluid_model.mpm.poisson_ratio.fill_(0.45)

        cfg = newton.solvers.SolverImplicitMPM.Config(voxel_size=0.09, max_iterations=30, tolerance=1e-4)
        self.fluid_solver = newton.solvers.SolverImplicitMPM(self.fluid_model, cfg)
        if getattr(self.fluid_solver, "_use_cuda_graph", False) and not wp.is_mempool_supported("cuda:0"):
            self.fluid_solver._use_cuda_graph = False
        self.fluid_s0 = self.fluid_model.state()
        self.fluid_s1 = self.fluid_model.state()
        self.fluid_ctrl = self.fluid_model.control()
        self.fluid_init_q = self.fluid_s0.particle_q.numpy().copy()

        self.step_count = 0
        self.reset()

    def reset(self) -> None:
        wp = self.wp
        self.step_count = 0
        # Reset robot
        wp.copy(self.robot_s0.joint_q, wp.array(np.array([-0.55, 0.65], dtype=np.float32), device="cuda:0"))
        self.robot_s0.joint_qd.zero_()
        self.newton.eval_fk(self.robot_model, self.robot_s0.joint_q, self.robot_s0.joint_qd, self.robot_s0)
        # Reset cloth
        wp.copy(self.cloth_s0.particle_q, wp.array(self.cloth_init_q, dtype=wp.vec3, device="cuda:0"))
        self.cloth_s0.particle_qd.zero_()
        # Reset fluid
        wp.copy(self.fluid_s0.particle_q, wp.array(self.fluid_init_q, dtype=wp.vec3, device="cuda:0"))
        self.fluid_s0.particle_qd.zero_()
        wp.synchronize_device("cuda:0")

    def step(self, dt: float = 1.0 / 60.0) -> None:
        wp = self.wp
        t = self.step_count * dt

        # Smooth sinusoidal joint targets for the 2-link robot arm
        q1_target = 0.72 * math.sin(2.4 * t)
        q2_target = 0.85 * math.cos(3.2 * t)
        wp.copy(
            self.robot_ctrl.joint_target_pos,
            wp.array(np.array([q1_target, q2_target], dtype=np.float32), device="cuda:0"),
        )
        self.robot_s0.clear_forces()
        self.robot_solver.step(self.robot_s0, self.robot_s1, self.robot_ctrl, None, dt)
        self.robot_s0, self.robot_s1 = self.robot_s1, self.robot_s0

        # Cloth VBD (2 substeps for crisp collision over sphere)
        contacts = self.cloth_model.collide(self.cloth_s0)
        for _ in range(2):
            self.cloth_s0.clear_forces()
            self.cloth_solver.step(self.cloth_s0, self.cloth_s1, self.cloth_ctrl, contacts, dt * 0.5)
            self.cloth_s0, self.cloth_s1 = self.cloth_s1, self.cloth_s0

        # Fluid MPM dam-break
        self.fluid_s0.clear_forces()
        self.fluid_solver.step(self.fluid_s0, self.fluid_s1, self.fluid_ctrl, None, dt)
        self.fluid_s0, self.fluid_s1 = self.fluid_s1, self.fluid_s0

        wp.synchronize_device("cuda:0")
        self.step_count += 1

    def read_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        robot_q = self.robot_s0.joint_q.numpy().copy()
        cloth_q = zup_to_yup_vec3(self.cloth_s0.particle_q.numpy().copy())
        fluid_q = zup_to_yup_vec3(self.fluid_s0.particle_q.numpy().copy())
        return robot_q, cloth_q, fluid_q


def build_usd_stage(stage, sim: RadeonMultiPhysicsWorld, tex: dict[str, Path]) -> dict[str, object]:
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    # Remove any auto-authored Kit default light so stage lighting & shadows stay balanced
    if stage.GetPrimAtPath("/Environment").IsValid():
        stage.RemovePrim("/Environment")
    UsdGeom.Xform.Define(stage, "/World")

    # Floor (UV checkerboard)
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([Gf.Vec3f(-7.5, 0, 7.5), Gf.Vec3f(7.5, 0, 7.5), Gf.Vec3f(7.5, 0, -7.5), Gf.Vec3f(-7.5, 0, -7.5)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv_f = UsdGeom.PrimvarsAPI(floor).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv_f.Set([Gf.Vec2f(0, 0), Gf.Vec2f(3, 0), Gf.Vec2f(3, 3), Gf.Vec2f(0, 3)])
    bind_pbr(stage, floor.GetPrim(), "/World/Mat/Floor", Gf.Vec3f(0.85, 0.85, 0.85), roughness=0.80, diffuse_tex=tex["checker"])

    # Normal-mapped architectural back wall
    wall = UsdGeom.Mesh.Define(stage, "/World/BackWall")
    wall.CreatePointsAttr([Gf.Vec3f(-7.5, 0, -3.2), Gf.Vec3f(7.5, 0, -3.2), Gf.Vec3f(7.5, 4.6, -3.2), Gf.Vec3f(-7.5, 4.6, -3.2)])
    wall.CreateFaceVertexCountsAttr([4])
    wall.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    wall.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv_w = UsdGeom.PrimvarsAPI(wall).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv_w.Set([Gf.Vec2f(0, 0), Gf.Vec2f(4, 0), Gf.Vec2f(4, 1.5), Gf.Vec2f(0, 1.5)])
    bind_pbr(stage, wall.GetPrim(), "/World/Mat/Wall", Gf.Vec3f(0.70, 0.75, 0.82), roughness=0.52, normal_tex=tex["normal"])

    # --- Robot pedestal + 2-link arm hierarchy ---
    ped = UsdGeom.Cylinder.Define(stage, "/World/Robot/Pedestal")
    ped.CreateRadiusAttr(0.32)
    ped.CreateHeightAttr(sim.robot_base_z)
    ped.CreateAxisAttr(UsdGeom.Tokens.y)
    ped.AddTranslateOp().Set(Gf.Vec3d(sim.robot_base_x, sim.robot_base_z * 0.5, 0.0))
    bind_pbr(stage, ped.GetPrim(), "/World/Mat/Pedestal", Gf.Vec3f(0.22, 0.24, 0.28), roughness=0.45, metallic=0.5)

    j1_xf = UsdGeom.Xform.Define(stage, "/World/Robot/Joint1")
    j1_xf.AddTranslateOp().Set(Gf.Vec3d(sim.robot_base_x, sim.robot_base_z, 0.0))
    j1_rot = j1_xf.AddRotateZOp()

    hub1 = UsdGeom.Sphere.Define(stage, "/World/Robot/Joint1/Hub1")
    hub1.CreateRadiusAttr(0.13)
    bind_pbr(stage, hub1.GetPrim(), "/World/Mat/GoldJoint", Gf.Vec3f(0.95, 0.74, 0.18), roughness=0.25, metallic=0.48)

    arm1 = UsdGeom.Capsule.Define(stage, "/World/Robot/Joint1/Link1")
    arm1.CreateRadiusAttr(0.085)
    arm1.CreateHeightAttr(sim.link1_len)
    arm1.CreateAxisAttr(UsdGeom.Tokens.y)
    arm1.AddTranslateOp().Set(Gf.Vec3d(0.0, sim.link1_len * 0.5, 0.0))
    bind_pbr(stage, arm1.GetPrim(), "/World/Mat/CobaltArm", Gf.Vec3f(0.12, 0.38, 0.92), roughness=0.28, metallic=0.30)

    j2_xf = UsdGeom.Xform.Define(stage, "/World/Robot/Joint1/Joint2")
    j2_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, sim.link1_len, 0.0))
    j2_rot = j2_xf.AddRotateZOp()

    hub2 = UsdGeom.Sphere.Define(stage, "/World/Robot/Joint1/Joint2/Hub2")
    hub2.CreateRadiusAttr(0.11)
    UsdShade.MaterialBindingAPI.Apply(hub2.GetPrim()).Bind(UsdShade.Material.Get(stage, "/World/Mat/GoldJoint"))

    arm2 = UsdGeom.Capsule.Define(stage, "/World/Robot/Joint1/Joint2/Link2")
    arm2.CreateRadiusAttr(0.068)
    arm2.CreateHeightAttr(sim.link2_len)
    arm2.CreateAxisAttr(UsdGeom.Tokens.y)
    arm2.AddTranslateOp().Set(Gf.Vec3d(0.0, sim.link2_len * 0.5, 0.0))
    bind_pbr(stage, arm2.GetPrim(), "/World/Mat/EmeraldArm", Gf.Vec3f(0.14, 0.74, 0.36), roughness=0.32, metallic=0.20)

    tip = UsdGeom.Sphere.Define(stage, "/World/Robot/Joint1/Joint2/EndEffector")
    tip.CreateRadiusAttr(0.09)
    tip.AddTranslateOp().Set(Gf.Vec3d(0.0, sim.link2_len, 0.0))
    UsdShade.MaterialBindingAPI.Apply(tip.GetPrim()).Bind(UsdShade.Material.Get(stage, "/World/Mat/GoldJoint"))

    # --- Center gold sphere + live deforming cloth mesh ---
    sphere = UsdGeom.Sphere.Define(stage, "/World/GoldSphere")
    sphere.CreateRadiusAttr(sim.sphere_r * 0.98)
    sphere.AddTranslateOp().Set(Gf.Vec3d(0.0, sim.sphere_z, 0.0))
    bind_pbr(stage, sphere.GetPrim(), "/World/Mat/GoldSphere", Gf.Vec3f(0.96, 0.74, 0.16), roughness=0.24, metallic=0.45)

    n = sim.cloth_dim + 1
    face_counts: list[int] = []
    face_indices: list[int] = []
    for r in range(sim.cloth_dim):
        for c in range(sim.cloth_dim):
            i0 = r * n + c
            i1 = i0 + 1
            i2 = i0 + n + 1
            i3 = i0 + n
            face_counts.append(4)
            face_indices.extend([i0, i1, i2, i3])

    cloth_mesh = UsdGeom.Mesh.Define(stage, "/World/SilkCloth")
    cloth_mesh.CreateFaceVertexCountsAttr(face_counts)
    cloth_mesh.CreateFaceVertexIndicesAttr(face_indices)
    cloth_mesh.CreateDoubleSidedAttr(True)
    cloth_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    cloth_pts_attr = cloth_mesh.CreatePointsAttr()
    bind_pbr(stage, cloth_mesh.GetPrim(), "/World/Mat/CrimsonCloth", Gf.Vec3f(0.84, 0.12, 0.15), roughness=0.55, metallic=0.05)

    # --- Right live MPM fluid droplets (PointInstancer) ---
    inst = UsdGeom.PointInstancer.Define(stage, "/World/FluidDroplets")
    proto = UsdGeom.Sphere.Define(stage, "/World/FluidDroplets/ProtoDroplet")
    proto.CreateRadiusAttr(0.044)
    bind_pbr(stage, proto.GetPrim(), "/World/Mat/CyanFluid", Gf.Vec3f(0.10, 0.68, 0.95), roughness=0.14, metallic=0.18)
    inst.CreatePrototypesRel().SetTargets([proto.GetPath()])
    n_fluid = len(sim.fluid_init_q)
    inst.CreateProtoIndicesAttr([0] * n_fluid)
    fluid_pos_attr = inst.CreatePositionsAttr()

    # --- Lighting (Studio Sky DomeLight IBL + shadow-casting DistantLight) ---
    dome = UsdLux.DomeLight.Define(stage, "/World/SkyDome")
    dome.CreateIntensityAttr(1.1)
    dome.CreateTextureFileAttr(str(tex["dome"]))
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)

    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(36.0)
    sun.CreateNormalizeAttr(True)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.88))
    sun.CreateAngleAttr(1.2)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-42.0, 34.0, 0.0))
    sh_api = UsdLux.ShadowAPI.Apply(sun.GetPrim())
    sh_api.CreateShadowEnableAttr(True)

    # --- Camera framing robot (left), cloth+sphere (center), fluid (right), and cast shadows ---
    cam = UsdGeom.Camera.Define(stage, "/World/DemoCamera")
    cam.CreateFocalLengthAttr(34.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
    cxf = UsdGeom.Xformable(cam)
    cxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 2.75, 7.6))
    cxf.AddRotateXYZOp().Set(Gf.Vec3f(-17.0, 0.0, 0.0))

    return {
        "j1_rot": j1_rot,
        "j2_rot": j2_rot,
        "cloth_pts_attr": cloth_pts_attr,
        "fluid_pos_attr": fluid_pos_attr,
    }


def sync_sim_to_usd(handles: dict[str, object], robot_q: np.ndarray, cloth_q: np.ndarray, fluid_q: np.ndarray) -> None:
    # Joint angle around Newton Y maps to -Z rotation in Y-up view plane
    handles["j1_rot"].Set(float(-math.degrees(robot_q[0])))
    handles["j2_rot"].Set(float(-math.degrees(robot_q[1])))
    handles["cloth_pts_attr"].Set(Vt.Vec3fArray.FromNumpy(cloth_q.astype(np.float32)))
    handles["fluid_pos_attr"].Set(Vt.Vec3fArray.FromNumpy(fluid_q.astype(np.float32)))


def image_changed_pixels(path_a: Path, path_b: Path, threshold: int = 12) -> int:
    def load(p: Path) -> np.ndarray:
        d = p.read_bytes()
        pos, ihdr, idat = 8, None, []
        while pos + 12 <= len(d):
            n = struct.unpack(">I", d[pos : pos + 4])[0]
            k = d[pos + 4 : pos + 8]
            pay = d[pos + 8 : pos + 8 + n]
            pos += 12 + n
            if k == b"IHDR":
                ihdr = pay
            elif k == b"IDAT":
                idat.append(pay)
        w, h, _bd, ct, *_ = struct.unpack(">IIBBBBB", ihdr)
        ch = _CHANNELS[ct]
        return np.frombuffer(_unfilter(zlib.decompress(b"".join(idat)), w, h, ch), dtype=np.uint8).reshape(h, w, ch)[:, :, :3].astype(np.int32)

    a, b = load(path_a), load(path_b)
    return int((np.abs(b - a).max(axis=2) >= threshold).sum())


async def capture_frame(viewport, path: Path) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    await asyncio.wait_for(next_viewport_frame_async(viewport, n_frames=6), timeout=30.0)
    res = capture_viewport_to_file(viewport, file_path=str(path), is_hdr=False)
    await asyncio.wait_for(res.wait_for_result(completion_frames=16), timeout=35.0)
    info = inspect_png(path)
    return {"path": str(path), "bytes": info["bytes"], "width": info["width"], "height": info["height"]}


async def main() -> None:
    app = omni.kit.app.get_app()
    for _ in range(180):
        if app.is_app_ready():
            break
        await app.next_update_async()

    settings = carb.settings.get_settings()
    settings.set("/rtx/useViewLightingMode", False)
    settings.set("/persistent/app/hydra/delegates/common/omniGlobalLightAdjustment", 1.0)

    capture_dir_env = os.environ.get("ISAAC_RADEON_DEMO_CAPTURE_DIR", "").strip()
    capture_mode = bool(capture_dir_env)
    tex_root = Path(capture_dir_env) / "textures" if capture_mode else ROOT / ".runtime" / "showcase-demo-textures"
    tex = generate_demo_textures(tex_root)

    sim = RadeonMultiPhysicsWorld()

    ctx = omni.usd.get_context()
    created, err = await ctx.new_stage_async()
    if not created:
        raise RuntimeError(f"new_stage_async failed: {err}")
    stage = ctx.get_stage()
    handles = build_usd_stage(stage, sim, tex)

    rq0, cq0, fq0 = sim.read_state()
    sync_sim_to_usd(handles, rq0, cq0, fq0)

    vp = None
    for _ in range(180):
        vp = get_active_viewport()
        if vp is not None:
            break
        await app.next_update_async()
    if vp is None:
        raise RuntimeError("no active viewport")
    vp.camera_path = "/World/DemoCamera"

    if capture_mode:
        out_dir = Path(capture_dir_env)
        key_steps = [0, 20, 45, 75]
        captures: dict[str, dict[str, object]] = {}
        t0 = time.perf_counter()

        for step_idx in range(max(key_steps) + 1):
            if step_idx > 0:
                sim.step()
                rq, cq, fq = sim.read_state()
                sync_sim_to_usd(handles, rq, cq, fq)
            if step_idx in key_steps:
                tag = f"step_{step_idx:03d}"
                captures[tag] = await capture_frame(vp, out_dir / f"showcase_{tag}.png")

        elapsed_s = time.perf_counter() - t0
        rq1, cq1, fq1 = sim.read_state()

        p_start = Path(captures["step_000"]["path"])
        p_end = Path(captures["step_075"]["path"])
        visual_delta_px = image_changed_pixels(p_start, p_end)

        robot_delta = float(np.abs(rq1 - rq0).max())
        cloth_drop_y = float(cq0[:, 1].mean() - cq1[:, 1].mean())
        cloth_span_y = float(cq1[:, 1].max() - cq1[:, 1].min())
        fluid_drop_y = float(fq0[:, 1].mean() - fq1[:, 1].mean())
        fluid_spread_xz = float(np.sqrt(fq1[:, 0].var() + fq1[:, 2].var()))
        fluid_init_spread = float(np.sqrt(fq0[:, 0].var() + fq0[:, 2].var()))

        passed = (
            robot_delta >= 0.25
            and cloth_drop_y >= 0.20
            and cloth_span_y >= 0.35
            and fluid_drop_y >= 0.15
            and fluid_spread_xz > fluid_init_spread * 1.15
            and visual_delta_px >= 15000
        )
        report = {
            "device": sim.device_name,
            "steps_simulated": max(key_steps),
            "elapsed_s": elapsed_s,
            "robot_max_joint_delta_rad": robot_delta,
            "cloth_mean_drop_m": cloth_drop_y,
            "cloth_drape_span_m": cloth_span_y,
            "fluid_mean_drop_m": fluid_drop_y,
            "fluid_init_spread_m": fluid_init_spread,
            "fluid_final_spread_m": fluid_spread_xz,
            "visual_changed_pixels_start_to_end": visual_delta_px,
            "captures": captures,
            "all_pass": bool(passed),
        }
        print("RADEON_SHOWCASE_DEMO=" + json.dumps(report, sort_keys=True), flush=True)
        app.post_uncancellable_quit(0 if passed else 3)
        return

    # Interactive live loop: continuously step robot + cloth + fluid on GPU and reset every 240 frames
    print(f"[radeon-showcase-demo] LIVE on {sim.device_name} — orbit camera freely; resets every 240 steps", flush=True)
    while app.is_running():
        if sim.step_count >= 240:
            sim.reset()
        sim.step()
        rq, cq, fq = sim.read_state()
        sync_sim_to_usd(handles, rq, cq, fq)
        await app.next_update_async()


if __name__ == "__main__":
    asyncio.ensure_future(main())
