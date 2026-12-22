# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the ROCm 10.x PyTorch overlay support and Isaac Lab on Kit + GPU PhysX rendering fixes."""

from __future__ import annotations

import importlib
import math
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "compat" / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class TorchScriptShimTest(unittest.TestCase):
    def _fake_torch(self, with_script: bool) -> types.ModuleType:
        torch = types.ModuleType("torch")
        torch.jit = types.ModuleType("torch.jit")
        if with_script:
            torch.jit.script = lambda fn: ("scripted", fn)
        return torch

    def test_restores_missing_decorators_as_identity(self) -> None:
        compat = importlib.import_module("isaac_radeon_torch_compat")
        torch = self._fake_torch(with_script=False)
        added = compat.apply(torch)
        self.assertIn("script", added)

        @torch.jit.script
        def f(x):
            return x + 1

        @torch.jit.unused
        def g(x):
            return x

        self.assertEqual(f(1), 2)
        self.assertEqual(g(3), 3)
        self.assertEqual(torch.jit.script(f)(1), 2)
        self.assertFalse(torch.jit.is_scripting())

    def test_leaves_a_torch_with_torchscript_alone(self) -> None:
        compat = importlib.import_module("isaac_radeon_torch_compat")
        torch = self._fake_torch(with_script=True)
        added = compat.apply(torch)
        self.assertNotIn("script", added)
        self.assertEqual(torch.jit.script(len)[0], "scripted")


class LensModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = importlib.import_module("compat.isaaclab_radeon_renderer")

    def _cfg(self, **dist) -> SimpleNamespace:
        return SimpleNamespace(spawn=SimpleNamespace(distortion=SimpleNamespace(**dist) if dist else None))

    def test_ideal_pinhole_has_no_lens_model(self) -> None:
        self.assertIsNone(self.mod._lens_model_from_camera_cfg(self._cfg(), 640, 360))
        self.assertIsNone(self.mod._lens_model_from_camera_cfg(SimpleNamespace(spawn=None), 640, 360))

    def test_opencv_fisheye_is_passed_through(self) -> None:
        lens = self.mod._lens_model_from_camera_cfg(
            self._cfg(model="opencvFisheye", fx=358.0, fy=358.0, cx=463.7, cy=258.8, k1=-0.0656, k2=0.0, k3=0.0,
                      k4=0.0, image_size=(880, 360), apply_lens_distortion=True, max_fov=math.pi),
            880, 360,
        )
        self.assertEqual(lens["model"], "opencvFisheye")
        self.assertAlmostEqual(lens["k1"], -0.0656)
        self.assertEqual((lens["src_width"], lens["src_height"]), (880.0, 360.0))
        self.assertAlmostEqual(lens["max_fov_rad"], 1.56)  # half of pi, capped at the shader's limit

    def test_apply_false_keeps_intrinsics_and_zeroes_coefficients(self) -> None:
        lens = self.mod._lens_model_from_camera_cfg(
            self._cfg(model="opencvPinhole", fx=600.0, fy=600.0, cx=320.0, cy=240.0, k1=0.1, p1=0.01,
                      image_size=(640, 480), apply_lens_distortion=False),
            640, 480,
        )
        self.assertEqual((lens["fx"], lens["cx"]), (600.0, 320.0))
        self.assertEqual((lens["k1"], lens["p1"]), (0.0, 0.0))


class UsdRenderModelTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            from pxr import Usd  # noqa: F401
        except Exception:
            self.skipTest("pxr (OpenUSD) is not installed for this interpreter")
        self.mod = importlib.import_module("compat.isaaclab_radeon_renderer")

    def test_duplicate_world_fixed_joint_is_skipped_but_a_single_one_kept(self) -> None:
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World/Robot/base")
        UsdGeom.Xform.Define(stage, "/World/Robot/arm")
        for path in ("/World/Robot/root_joint", "/World/Robot/base/FixedJoint"):
            UsdPhysics.FixedJoint.Define(stage, path).CreateBody1Rel().SetTargets(["/World/Robot/base"])
        rev = UsdPhysics.RevoluteJoint.Define(stage, "/World/Robot/shoulder")
        rev.CreateBody0Rel().SetTargets(["/World/Robot/base"])
        rev.CreateBody1Rel().SetTargets(["/World/Robot/arm"])
        skipped = self.mod._duplicate_fixed_joint_paths(stage, "/World")
        self.assertEqual(len(skipped), 1)  # one of the two world-base joints stays, the revolute joint is untouched
        self.assertIn(skipped[0], ("/World/Robot/root_joint", "/World/Robot/base/FixedJoint"))
        stage.RemovePrim(skipped[0])
        self.assertEqual(self.mod._duplicate_fixed_joint_paths(stage, "/World"), [])

    def test_draw_mask_follows_usd_visibility_and_purpose(self) -> None:
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/World/wall")  # collider that is also the visual
        UsdGeom.Cube.Define(stage, "/World/hidden").MakeInvisible()
        UsdGeom.Cube.Define(stage, "/World/guide").CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdGeom.Mesh.Define(stage, "/World/link/visual")
        labels = ["/World/wall", "/World/hidden", "/World/guide", "/World/link/visual", "/World/link/visual", "no/usd/prim"]
        flags = [False, True, False, False, True, True]
        mask = self.mod._usd_shape_draw_mask(stage, labels, flags)
        # wall: drawn although flagged hidden; hidden and guide prims: never; one shape per prim (the flagged one);
        # a shape without a USD gprim keeps its flag
        self.assertEqual(mask, [True, False, False, False, True, True])


class UsdLookTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            from pxr import Usd  # noqa: F401
        except Exception:
            self.skipTest("pxr (OpenUSD) is not installed for this interpreter")
        self.mod = importlib.import_module("compat.isaaclab_radeon_renderer")

    def _stage_with_preview_material(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World/Mat")
        mesh = UsdGeom.Mesh.Define(stage, "/World/Mat/Mesh")
        asset_look = UsdShade.Material.Define(stage, "/World/Mat/Looks/Rubber")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(asset_look)
        look = UsdShade.Material.Define(stage, "/World/Looks/surface")
        shader = UsdShade.Shader.Define(stage, "/World/Looks/surface/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        colour = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        colour.Set(Gf.Vec3f(0.1, 0.2, 0.3))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/Mat")).Bind(
            look, UsdShade.Tokens.strongerThanDescendants
        )
        return stage, colour

    def test_material_is_the_one_usd_resolves_and_follows_edits(self) -> None:
        from pxr import Gf

        stage, colour = self._stage_with_preview_material()
        mat = self.mod._bound_material_prim(stage, "/World/Mat/Mesh")
        self.assertEqual(str(mat.GetPath()), "/World/Looks/surface")  # the stronger binding on the parent wins
        props = self.mod._extract_usd_pbr_materials(stage, [mat])["/World/Looks/surface"]
        self.assertAlmostEqual(props["albedo"][2], 0.3, places=5)
        self.assertAlmostEqual(props["roughness"], 0.9, places=5)
        colour.Set(Gf.Vec3f(0.5, 0.5, 0.5))  # a reset-time recolour
        self.assertAlmostEqual(self.mod._extract_usd_pbr_materials(stage, [mat])["/World/Looks/surface"]["albedo"][0], 0.5)
        self.assertIsNone(self.mod._bound_material_prim(stage, "/World/Missing"))

    def test_omnipbr_tint_multiplies_the_default_constant(self) -> None:
        from pxr import Gf, Sdf, Usd, UsdShade

        stage = Usd.Stage.CreateInMemory()
        mat = UsdShade.Material.Define(stage, "/Looks/Silver")
        shader = UsdShade.Shader.Define(stage, "/Looks/Silver/Shader")
        shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 1.0, 0.0))
        props = self.mod._extract_usd_pbr_materials(stage, [mat.GetPrim()])["/Looks/Silver"]
        self.assertAlmostEqual(props["albedo"][0], 0.1, places=5)
        self.assertAlmostEqual(props["albedo"][1], 0.2, places=5)

    def test_light_colour_temperature_and_hidden_lights(self) -> None:
        from pxr import Usd, UsdGeom, UsdLux

        stage = Usd.Stage.CreateInMemory()
        light = UsdLux.RectLight.Define(stage, "/World/Light")
        light.CreateIntensityAttr(500.0)
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(3000.0)
        warm = self.mod._extract_usd_lights(stage)[0][0]
        self.assertGreater(warm.color[0], warm.color[2] * 2)  # 3000 K is much redder than blue
        light.CreateExposureAttr(1.0)
        self.assertAlmostEqual(self.mod._extract_usd_lights(stage)[0][0].intensity / warm.intensity, 2.0, places=3)
        UsdGeom.Imageable(light.GetPrim()).MakeInvisible()
        self.assertEqual(len(self.mod._extract_usd_lights(stage)[0]), 0)

    def test_srgb_to_linear(self) -> None:
        lin = self.mod._srgb_to_linear((0.0, 0.5, 1.0))
        self.assertAlmostEqual(lin[0], 0.0)
        self.assertAlmostEqual(lin[1], 0.21404, places=4)
        self.assertAlmostEqual(lin[2], 1.0)


class UsdLookGeometryAndLightScaleTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            from pxr import Usd  # noqa: F401
        except Exception:
            self.skipTest("pxr (OpenUSD) is not installed for this interpreter")
        self.mod = importlib.import_module("compat.isaaclab_radeon_renderer")

    def test_world_scale_follows_a_scale_op_written_after_the_model_was_built(self) -> None:
        from pxr import Gf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        box = UsdGeom.Cube.Define(stage, "/World/Clutter")
        xf = UsdGeom.Xformable(box.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
        xf.AddRotateZOp().Set(30.0)
        scale = xf.AddScaleOp()
        before = self.mod._usd_world_scale(stage, "/World/Clutter")
        scale.Set(Gf.Vec3d(0.1, 0.2, 0.3))
        after = self.mod._usd_world_scale(stage, "/World/Clutter")
        for got, want in zip(after / before, (0.1, 0.2, 0.3)):
            self.assertAlmostEqual(float(got), want, places=6)
        pos, quat = self.mod._usd_world_pose(stage, "/World/Clutter")
        self.assertEqual([round(float(v), 5) for v in pos], [1.0, 2.0, 3.0])
        self.assertAlmostEqual(float(sum(q * q for q in quat)), 1.0, places=5)  # a rotation, scale removed

    def test_library_mdl_without_inputs_gets_its_default_look(self) -> None:
        from pxr import Sdf, Usd, UsdShade

        stage = Usd.Stage.CreateInMemory()
        mat = UsdShade.Material.Define(stage, "/World/Looks/Rubber_Smooth")
        shader = UsdShade.Shader.Define(stage, "/World/Looks/Rubber_Smooth/Shader")
        shader.GetPrim().CreateAttribute("info:mdl:sourceAsset", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath("https://example.invalid/Materials/Base/Plastics/Rubber_Smooth.mdl")
        )
        mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        props = self.mod._extract_usd_pbr_materials(stage, [mat.GetPrim()])["/World/Looks/Rubber_Smooth"]
        self.assertLess(max(props["albedo"]), 0.05)

    def test_linear_light_mapping_is_proportional_to_exposure(self) -> None:
        from pxr import Usd, UsdLux

        stage = Usd.Stage.CreateInMemory()
        rect = UsdLux.RectLight.Define(stage, "/World/Lamp")
        rect.CreateIntensityAttr(500.0)
        dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
        dome.CreateIntensityAttr(1000.0)

        def read(exposure: float, linear: bool) -> tuple[float, float]:
            rect.CreateExposureAttr(exposure)
            dome.CreateExposureAttr(exposure)
            lights, _, _ = self.mod._extract_usd_lights(stage, linear=linear)
            by_type = {round(float(ld.type)): float(ld.intensity) for ld in lights}
            return by_type[2], by_type[4]

        lamp0, sky0 = read(0.0, True)
        lamp_dim, sky_dim = read(-3.0, True)
        self.assertAlmostEqual(lamp_dim / lamp0, 0.125, places=5)
        self.assertAlmostEqual(sky_dim / sky0, 0.125, places=5)
        self.assertAlmostEqual(lamp0, read(0.0, False)[0], places=5)  # same operating point as the default mapping
        self.assertGreater(read(-3.0, False)[0], lamp0)  # the default mapping jumps up below 200: not for DR

    def test_dome_hidden_from_camera(self) -> None:
        from pxr import Sdf, Usd, UsdLux

        stage = Usd.Stage.CreateInMemory()
        self.assertFalse(self.mod._usd_dome_hidden_from_camera(stage))  # no dome
        dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
        self.assertFalse(self.mod._usd_dome_hidden_from_camera(stage))  # not authored: shown
        attr = dome.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool)
        attr.Set(False)
        self.assertTrue(self.mod._usd_dome_hidden_from_camera(stage))
        attr.Set(True)
        self.assertFalse(self.mod._usd_dome_hidden_from_camera(stage))


class MeshVertexUploadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = importlib.import_module("compat.isaaclab_radeon_renderer")
        self.cls = getattr(self.mod, "RadeonPathTracerRenderer", None)
        if self.cls is None:
            self.skipTest("Isaac Lab is not importable for this interpreter")

    def test_only_changed_meshes_are_sent_to_the_engine(self) -> None:
        import types

        import numpy as np

        sent: list[int] = []
        mesh_a = types.SimpleNamespace(vertices=np.zeros((4, 3), np.float32), normals=None)
        mesh_b = types.SimpleNamespace(vertices=np.ones((5, 3), np.float32), normals=None)
        renderer = types.SimpleNamespace(
            _scene_uploaded=True,
            _always_upload_mesh_vertices=False,
            _deformable_mesh_refs=[(0, mesh_a, 4), (1, mesh_a, 4), (2, mesh_b, 5)],  # two instances draw mesh_a
            _mesh_vertex_marks={
                id(mesh_a): self.mod._mesh_vertex_mark(mesh_a.vertices),
                id(mesh_b): self.mod._mesh_vertex_mark(mesh_b.vertices),
            },
            update_mesh_vertices=lambda index, positions, normals=None: sent.append(index),
        )
        self.cls.update_geometries(renderer)
        self.assertEqual(sent, [])  # rigid: nothing moved since the upload
        mesh_a.vertices[0, 0] = 0.5  # a deformable mesh changed in place
        self.cls.update_geometries(renderer)
        self.assertEqual(sent, [0, 1])
        sent.clear()
        self.cls.update_geometries(renderer)
        self.assertEqual(sent, [])
        renderer._always_upload_mesh_vertices = True  # ISAAC_RADEON_PT_ALWAYS_UPLOAD_MESHES=1
        self.cls.update_geometries(renderer)
        self.assertEqual(sent, [0, 1, 2])

    def test_viewport_updates_are_left_alone_unless_asked(self) -> None:
        saved = os.environ.pop("ISAAC_RADEON_PT_VIEWPORT_UPDATES", None)
        try:
            self.assertFalse(self.mod._maybe_stop_viewport_updates())
        finally:
            if saved is not None:
                os.environ["ISAAC_RADEON_PT_VIEWPORT_UPDATES"] = saved


class EnginePerCameraSizeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = importlib.import_module("compat.isaaclab_radeon_renderer")
        self.cfg_cls = getattr(self.mod, "RadeonPathTracerRendererCfg", None)
        if self.cfg_cls is None:
            self.skipTest("Isaac Lab is not importable for this interpreter")

    def test_engine_group_separates_otherwise_equal_configs(self) -> None:
        first, second, wrist = self.cfg_cls(), self.cfg_cls(), self.cfg_cls()
        self.assertEqual(first, second)  # Isaac Lab hands equal configs one shared renderer (one engine)
        wrist.engine_group = "wrist"
        self.assertNotEqual(first, wrist)  # ... and a config with another label a renderer of its own

    def test_temporal_history_stays_on_unless_asked(self) -> None:
        self.assertTrue(self.cfg_cls().temporal_history)


class BodyFramePoseMathTest(unittest.TestCase):
    def test_pose_follows_the_body(self) -> None:
        try:
            import torch
        except Exception:
            self.skipTest("torch is not installed for this interpreter")
        frames = importlib.import_module("isaac_radeon_lab_frames")
        s = math.sqrt(0.5)
        # body was at the origin, unrotated; it is now at (1, 0, 0), yawed +90 deg; the camera sat at (0.1, 0, 0)
        was = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        now = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, s, s]])
        p_c, q_c = torch.tensor([[0.1, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        q_was_inv = frames._q_conj(was[:, 3:])
        p = now[:, :3] + frames._q_rot(now[:, 3:], frames._q_rot(q_was_inv, p_c - was[:, :3]))
        q = frames._q_mul(now[:, 3:], frames._q_mul(q_was_inv, q_c))
        self.assertTrue(torch.allclose(p, torch.tensor([[1.0, 0.1, 0.0]]), atol=1e-6))
        self.assertTrue(torch.allclose(q, now[:, 3:], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
