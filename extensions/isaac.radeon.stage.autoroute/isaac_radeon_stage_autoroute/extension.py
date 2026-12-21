# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Zero-config Kit extension that makes official Isaac Sim USD scenes & scripts work on AMD Radeon.

Automatically handles BOTH:
  1. Opened USD stages (Content Browser, Assets Browser, SimReady Explorer, File -> Open,
     Python `open_stage()`): deactivates NVIDIA RTX-only OmniGraph sensor nodes in the
     stage's Session Layer (never modifying read-only official S3/local USDs) and enables
     `UsdLux.ShadowAPI` on DistantLights when no shadow light is active yet.
  2. Live simulation playback (`TimelineEventType.PLAY`): discovers any `ROS2CameraHelper`,
     `ROS2CameraInfoHelper`, and `ROS2RtxLidarHelper` OmniGraph nodes (whether loaded from
     USD or created dynamically via `og.Controller.edit()`) and publishes their exact ROS 2
     topics (`Image` rgb8/32FC1, `CameraInfo`, `LaserScan`, `PointCloud2`) using the
     hardware Vulkan Ray-Query P17 backend.

Opt out at any time with `ISAAC_RADEON_DISABLE_AUTOROUTE=1`.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import sys

import carb
import omni.ext
import omni.kit.app
import omni.timeline
import omni.usd

from .ros2_og_router import RadeonOgSensorRouter


def _ensure_compat_python_path() -> None:
    repo_root = os.environ.get("ISAAC_RADEON_BRIDGE_ROOT", "").strip()
    candidates = []
    if repo_root:
        candidates.append(Path(repo_root) / "compat" / "python")
    candidates.append(Path(__file__).resolve().parents[3] / "compat" / "python")
    for c in candidates:
        if c.is_dir() and str(c) not in sys.path:
            sys.path.insert(0, str(c))


class _FsdUsdSkelBridge:
    """Evaluates UsdSkel skinning into the Session Layer when Fabric Scene Delegate is active.

    OpenUSD's UsdImagingDelegate skins meshes via HdExtComputation (handled natively in
    HdRadeonPathTracer C++), whereas Isaac Sim's default Fabric Scene Delegate
    (`usdrt::hydra::SceneDelegate`) omits HdExtComputation primvars for UsdSkel.
    This bridge has zero overhead on stages without UsdSkel.Root prims and never
    mutates source USD layers.
    """

    def __init__(self) -> None:
        self._stage_id: int | None = None
        self._prim_count: int = -1
        self._last_timecode: float | None = None
        self._rest_points: dict[str, object] = {}
        self._bindings: list[tuple[object, object, str]] = []
        self._has_skel: bool = False

    def reset(self) -> None:
        self._stage_id = None
        self._prim_count = -1
        self._last_timecode = None
        self._rest_points.clear()
        self._bindings.clear()
        self._has_skel = False

    def _scan_stage(self, stage) -> None:
        from pxr import Usd, UsdGeom, UsdSkel

        self._rest_points.clear()
        self._bindings.clear()
        self._has_skel = False
        self._last_timecode = None

        skel_roots = [p for p in stage.Traverse() if p.IsActive() and p.IsA(UsdSkel.Root)]
        if not skel_roots:
            return

        cache = UsdSkel.Cache()
        for root_prim in skel_roots:
            root = UsdSkel.Root(root_prim)
            cache.Populate(root, Usd.TraverseInstanceProxies())
            for binding in cache.ComputeSkelBindings(root, Usd.TraverseInstanceProxies()):
                skel = binding.GetSkeleton()
                sq = cache.GetSkelQuery(skel)
                if not sq:
                    continue
                for skin_q in binding.GetSkinningTargets():
                    mesh_prim = skin_q.GetPrim()
                    if not mesh_prim or not mesh_prim.IsA(UsdGeom.Mesh):
                        continue
                    pts_attr = UsdGeom.Mesh(mesh_prim).GetPointsAttr()
                    rest = pts_attr.Get(Usd.TimeCode.Default())
                    if not rest:
                        continue
                    mpath = str(mesh_prim.GetPath())
                    self._rest_points[mpath] = rest
                    self._bindings.append((sq, skin_q, mpath))
        self._has_skel = bool(self._bindings)

    def sync(self, stage, time_sec: float) -> bool:
        if stage is None or os.environ.get("ISAAC_RADEON_DISABLE_USDSKEL_FSD", "0") == "1":
            return False
        try:
            import carb.settings

            if not bool(carb.settings.get_settings().get("/app/useFabricSceneDelegate")):
                return False
        except Exception:
            pass

        stage_id = id(stage)
        # Fast-path rescan only when stage object or prim count changes.
        if stage_id != self._stage_id:
            self._stage_id = stage_id
            self._prim_count = sum(1 for _ in stage.Traverse())
            self._scan_stage(stage)
        elif not self._has_skel:
            cur_count = sum(1 for _ in stage.Traverse())
            if cur_count != self._prim_count:
                self._prim_count = cur_count
                self._scan_stage(stage)

        if not self._has_skel:
            return False

        from pxr import Usd, UsdGeom, Vt

        tcps = float(stage.GetTimeCodesPerSecond() or 24.0)
        tc = round(float(time_sec) * tcps, 4)
        if self._last_timecode is not None and abs(tc - self._last_timecode) < 1e-4:
            return False
        self._last_timecode = tc

        sess = stage.GetSessionLayer()
        updated = False
        with Usd.EditContext(stage, sess):
            for sq, skin_q, mpath in self._bindings:
                prim = stage.GetPrimAtPath(mpath)
                if not prim or not prim.IsValid():
                    continue
                rest = self._rest_points.get(mpath)
                if not rest:
                    continue
                xforms = sq.ComputeSkinningTransforms(tc)
                if not xforms:
                    continue
                out_pts = Vt.Vec3fArray(rest)
                if skin_q.ComputeSkinnedPoints(xforms, out_pts, tc):
                    UsdGeom.Mesh(prim).GetPointsAttr().Set(out_pts)
                    updated = True
        return updated


def _normalize_storm_photometric_lights(stage) -> int:
    """Normalize Omniverse photometric light intensities in Session Layer for Hydra Storm.

    NVIDIA RTX scenes author DomeLight intensity ~1000 and RectLight/SphereLight ~15000+,
    expecting RTX auto-exposure. OpenUSD Hydra Storm has no auto-exposure and clips every
    surface to (255, 255, 255) pure white unless normalized. Never mutates source USD layers.
    """
    if stage is None:
        return 0
    try:
        import carb.settings

        if str(carb.settings.get_settings().get("/pxr/rendermode") or "") != "HdStormRendererPlugin":
            return 0
    except Exception:
        return 0

    from pxr import Usd

    adjusted = 0
    sess = stage.GetSessionLayer()
    with Usd.EditContext(stage, sess):
        for prim in stage.Traverse():
            if not prim.IsActive():
                continue
            ptype = str(prim.GetTypeName() or "")
            if "Light" not in ptype:
                continue
            for attr_name in ("inputs:intensity", "intensity"):
                if not prim.HasAttribute(attr_name):
                    continue
                val = prim.GetAttribute(attr_name).Get()
                if not isinstance(val, (int, float)):
                    continue
                v = float(val)
                new_v = None
                if ptype == "DomeLight" and v > 20.0:
                    new_v = max(0.25, min(1.2, v / 1000.0))
                elif ptype == "DistantLight" and v > 50.0:
                    new_v = max(0.5, min(4.0, v / 1000.0))
                elif ptype in ("RectLight", "SphereLight", "DiskLight", "CylinderLight") and v > 200.0:
                    new_v = max(0.5, min(5.0, v / 4000.0))
                if new_v is not None:
                    prim.GetAttribute(attr_name).Set(new_v)
                    adjusted += 1
    return adjusted


def _apply_newton_radeon_compat() -> bool:
    """Disable unsupported CUDA 12.4+ conditional graph capture in isaacsim.physics.newton on ZLUDA.

    Upstream `isaacsim.physics.newton/impl/extension.py` constructs `NewtonConfig()` with
    hardcoded `use_cuda_graph=True` and overwrites the `.kit` setting
    `/exts/isaacsim.physics.newton/capture_graph_physics_step`. On ROCm/HIP/ZLUDA, Warp's
    `wp_cuda_graph_insert_while` returns CUDA error 801 (`CUDA_ERROR_NOT_SUPPORTED`).
    Disabling graph capture lets Newton MuJoCo-Warp / XPBD step directly on `cuda:0`.
    """
    if os.environ.get("ISAAC_RADEON_NEWTON_CUDA_GRAPH", "0") == "1":
        return False
    try:
        import isaacsim.physics.newton.impl.extension as newton_ext
    except Exception:
        return False
    ns = getattr(newton_ext, "_newton_stage", None)
    cfg = getattr(ns, "cfg", None)
    if cfg is None:
        return False
    patched = False
    if getattr(cfg, "use_cuda_graph", False):
        cfg.use_cuda_graph = False
        patched = True
        try:
            import carb.settings

            carb.settings.get_settings().set("/exts/isaacsim.physics.newton/capture_graph_physics_step", False)
        except Exception:
            pass
        carb.log_info(
            "[isaac.radeon.stage.autoroute] Disabled Newton CUDA conditional graph capture "
            "(use_cuda_graph=False) for ZLUDA/Radeon compatibility"
        )

    # Zero-impact fallback for official Omniverse open-sheet architectural wall colliders
    # (e.g. `small_warehouse_digital_twin.usd`'s `POLYFACE_*` walls) that have zero enclosed 3D
    # volume and cause MuJoCo 3.12's `MjSpec.compile()` to raise
    # `Error: mesh volume is too small ... Try setting inertia to shell` or
    # `Error: eigenvalue of mesh inertia must be positive`.
    # Normal solid meshes never hit the retry path.
    try:
        import re
        import mujoco  # type: ignore

        spec_cls = getattr(mujoco, "MjSpec", None)
        if spec_cls is not None and not getattr(spec_cls, "_radeon_shell_retry_patched", False):
            orig_compile = spec_cls.compile

            def _compile_with_shell_mesh_fallback(self, *args, **kwargs):
                inertia_ns = getattr(mujoco, "mjtMeshInertia", None)
                shell_enum = getattr(inertia_ns, "mjMESH_INERTIA_SHELL", None)
                legacy_enum = getattr(inertia_ns, "mjMESH_INERTIA_LEGACY", None)
                if shell_enum is None:
                    return orig_compile(self, *args, **kwargs)
                mesh_by_name = {
                    str(getattr(m, "name", "")): m
                    for m in getattr(self, "meshes", ())
                    if getattr(m, "name", None)
                }
                upgraded: dict[str, int] = {}
                for _attempt in range(128):
                    try:
                        return orig_compile(self, *args, **kwargs)
                    except Exception as exc:
                        msg = str(exc)
                        if (
                            "mesh volume is too small" not in msg
                            and "eigenvalue of mesh inertia must be positive" not in msg
                        ):
                            raise
                        m_name = None
                        m_match = re.search(r"Element name '([^']+)'", msg)
                        if m_match:
                            m_name = m_match.group(1)
                        else:
                            m_match = re.search(r":\s+([^\s]+)", msg)
                            if m_match:
                                m_name = m_match.group(1)
                        target = mesh_by_name.get(m_name or "")
                        if target is not None:
                            stage_idx = upgraded.get(m_name or "", 0)
                            if stage_idx == 0:
                                target.inertia = shell_enum
                                upgraded[m_name or ""] = 1
                                continue
                            if stage_idx == 1 and legacy_enum is not None:
                                target.inertia = legacy_enum
                                upgraded[m_name or ""] = 2
                                continue
                        # Fallback: if name wasn't found once, promote all remaining meshes to SHELL once
                        if "__all__" not in upgraded:
                            upgraded["__all__"] = 1
                            for mm in mesh_by_name.values():
                                try:
                                    mm.inertia = shell_enum
                                except Exception:
                                    pass
                            continue
                        raise
                return orig_compile(self, *args, **kwargs)

            spec_cls.compile = _compile_with_shell_mesh_fallback  # type: ignore[method-assign]
            spec_cls._radeon_shell_retry_patched = True  # type: ignore[attr-defined]
    except Exception:
        pass

    return patched


def _sanitize_newton_zero_extent_colliders(stage) -> list[str]:
    """Sanitize zero-extent non-plane colliders in USD Session Layer for Newton 0.6.1 compatibility.

    Official Omniverse assets (e.g. `small_warehouse_digital_twin.usd`) can contain `Cube` or
    other non-plane shapes with `PhysicsCollisionAPI` whose `size` or effective world scale on at
    least one axis is zero, which causes Newton 0.6.1 to raise
    `ValueError: Only plane shapes are allowed to have a size of zero` on Play.
    All repairs are written strictly into `stage.GetSessionLayer()` so source USD files remain untouched.
    """
    if stage is None or os.environ.get("ISAAC_RADEON_NEWTON_SANITIZE_COLLIDERS", "1") == "0":
        return []
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    except Exception:
        return []

    repaired: list[str] = []
    eps = 1e-4
    min_dim = 1e-3
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    sess = stage.GetSessionLayer()
    if sess is None:
        return []

    with Usd.EditContext(stage, sess):
        for prim in stage.Traverse():
            if not prim.IsActive():
                continue
            tname = str(prim.GetTypeName() or "")
            if tname not in ("Cube", "Sphere", "Cylinder", "Cone", "Capsule", "Mesh"):
                continue
            has_col = prim.HasAPI(UsdPhysics.CollisionAPI)
            if not has_col:
                ca = prim.GetAttribute("physics:collisionEnabled")
                has_col = bool(ca and ca.IsValid() and ca.Get())
            if not has_col:
                continue
            col_en_attr = prim.GetAttribute("physics:collisionEnabled")
            if col_en_attr and col_en_attr.IsValid() and col_en_attr.Get() is False:
                continue

            changed = False
            # Compute world transform determinant & axis lengths.
            # When det3 < 0 (any odd-axis reflection), Warp's `wp.transform_decompose()` negates ALL 3
            # scale components to preserve det(R)=+1, causing Newton's `SolverMuJoCo` (`np.any(size > 0.0)`)
            # to raise `AssertionError: Only plane shapes are allowed to have a size of zero`
            # (e.g. floor tapes in `small_warehouse_digital_twin.usd`).
            m = xcache.GetLocalToWorldTransform(prim)
            det3 = (
                float(m[0][0]) * (float(m[1][1]) * float(m[2][2]) - float(m[1][2]) * float(m[2][1]))
                - float(m[0][1]) * (float(m[1][0]) * float(m[2][2]) - float(m[1][2]) * float(m[2][0]))
                + float(m[0][2]) * (float(m[1][0]) * float(m[2][1]) - float(m[1][1]) * float(m[2][0]))
            )
            ax_lens = [
                math.sqrt(m[r][0] * m[r][0] + m[r][1] * m[r][1] + m[r][2] * m[r][2])
                for r in range(3)
            ]

            # 0) Reflected or flat/degenerate Mesh collider
            if tname == "Mesh":
                if det3 < -1e-12 or any(L < eps for L in ax_lens):
                    prim.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
                    changed = True
                else:
                    approx_attr = prim.GetAttribute("physics:approximation")
                    approx = str(approx_attr.Get() or "").strip() if (approx_attr and approx_attr.IsValid()) else ""
                    if approx in ("boundingCube", "boundingSphere"):
                        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                        if pts and len(pts) >= 2:
                            xs = [float(p[0]) for p in pts]
                            ys = [float(p[1]) for p in pts]
                            zs = [float(p[2]) for p in pts]
                            spans = (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
                            if any(sp < eps for sp in spans):
                                prim.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set("none")
                                changed = True
                if changed:
                    repaired.append(str(prim.GetPath()))
                continue

            # 1) Check intrinsic geometric dimension attributes (size / radius / height)
            if tname == "Cube":
                sz_a = UsdGeom.Cube(prim).GetSizeAttr()
                sz = float(sz_a.Get()) if (sz_a and sz_a.IsValid() and sz_a.Get() is not None) else 2.0
                if abs(sz) < eps:
                    sz_a.Set(min_dim)
                    changed = True
            elif tname == "Sphere":
                ra = UsdGeom.Sphere(prim).GetRadiusAttr()
                rv = float(ra.Get()) if (ra and ra.IsValid() and ra.Get() is not None) else 1.0
                if abs(rv) < eps:
                    ra.Set(min_dim)
                    changed = True
            elif tname in ("Cylinder", "Cone", "Capsule"):
                for aname in ("radius", "height"):
                    a = prim.GetAttribute(aname)
                    if a and a.IsValid() and a.Get() is not None and abs(float(a.Get())) < eps:
                        a.Set(min_dim)
                        changed = True

            # 2) Check effective world-space reflection / scale axes (catches reflected or flattened Cube/Sphere colliders)
            if det3 < -1e-12:
                prim.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
                changed = True
            elif any(L < eps for L in ax_lens):
                # Try clamping local xformOp:scale in Session Layer if it caused the zero axis
                scale_fixed = False
                sc_attr = prim.GetAttribute("xformOp:scale")
                if sc_attr and sc_attr.IsValid() and sc_attr.Get() is not None:
                    sv = sc_attr.Get()
                    if any(abs(float(sv[i])) < eps for i in range(3)):
                        ns = [
                            (math.copysign(min_dim, float(sv[i])) if float(sv[i]) != 0.0 else min_dim)
                            if abs(float(sv[i])) < eps
                            else float(sv[i])
                            for i in range(3)
                        ]
                        try:
                            if isinstance(sv, Gf.Vec3d):
                                sc_attr.Set(Gf.Vec3d(*ns))
                            else:
                                sc_attr.Set(Gf.Vec3f(*ns))
                            scale_fixed = True
                            changed = True
                        except Exception:
                            scale_fixed = False
                if not scale_fixed:
                    # Ancestor has zero scale (e.g. hidden/degenerate group) -> disable degenerate collider in Session Layer
                    prim.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
                    changed = True

            if changed:
                repaired.append(str(prim.GetPath()))

    if repaired:
        carb.log_info(
            f"[isaac.radeon.stage.autoroute] Sanitized {len(repaired)} zero-extent collider(s) "
            f"in USD Session Layer for Newton compatibility: {repaired[:8]}"
        )
    return repaired


class _NewtonFabricToUsdBridge:
    """Mirrors live Newton GPU body poses into the USD Session Layer when UsdImaging drives Hydra.

    `isaacsim.physics.newton` writes dynamic rigid-body transforms (`body_q`) only to Fabric
    (`omni:fabric:worldMatrix`). When `/app/useFabricSceneDelegate=false` (default on the Radeon
    compatibility lane so UsdImaging feeds full MDL/MaterialX/UsdSkel/HdGeomSubset scenes to
    `HdRadeonPathTracer` and `HdStormRendererPlugin`), this bridge mirrors only the active dynamic
    Newton bodies into the stage's Session Layer while playing and cleanly strips those Session
    Layer overrides on STOP/CLOSE (never mutating source USD layers).
    """

    def __init__(self) -> None:
        self._cache_key: tuple[int, int] | None = None
        self._last_step_id: tuple[int, int] | None = None
        self._entries: list[tuple[int, str, str, object, object]] = []
        self._body_idx_by_path: dict[str, int] = {}
        self._touched_paths: list[str] = []
        self._touched_set: set[str] = set()

    def reset(self) -> None:
        self._cache_key = None
        self._last_step_id = None
        self._entries.clear()
        self._body_idx_by_path.clear()
        self._touched_paths.clear()
        self._touched_set.clear()

    def restore(self, stage) -> int:
        """Remove Session-Layer transform overrides written during Play so Stop resets cleanly."""
        if not self._touched_paths:
            self.reset()
            return 0
        restored = 0
        if stage is not None:
            try:
                sess = stage.GetSessionLayer()
                if sess is not None:
                    for path in reversed(self._touched_paths):
                        pspec = sess.GetPrimAtPath(path)
                        if pspec is None:
                            continue
                        changed = False
                        for prop_name in ("xformOp:transform", "xformOpOrder"):
                            if prop_name in pspec.properties:
                                del pspec.properties[prop_name]
                                changed = True
                        if changed:
                            restored += 1
                        if (
                            not pspec.properties
                            and not pspec.nameChildren
                            and pspec.nameParent is not None
                            and pspec.name in pspec.nameParent.nameChildren
                        ):
                            del pspec.nameParent.nameChildren[pspec.name]
            except Exception:
                pass
        self.reset()
        return restored

    def _build_cache(self, stage, model) -> None:
        from pxr import Gf, Usd, UsdGeom

        self._entries.clear()
        self._body_idx_by_path.clear()
        labels = list(getattr(model, "body_label", None) or ())
        for idx, raw_path in enumerate(labels):
            pstr = str(raw_path)
            if pstr:
                self._body_idx_by_path[pstr] = idx

        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        for idx, raw_path in enumerate(labels):
            pstr = str(raw_path)
            if not pstr:
                continue
            prim = stage.GetPrimAtPath(pstr)
            if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Xformable):
                continue
            xf = UsdGeom.Xformable(prim)
            local_m = xf.GetLocalTransformation(Usd.TimeCode.Default())
            scale_vec = Gf.Transform(local_m).GetScale()
            scale_m = Gf.Matrix4d(1.0)
            scale_m.SetScale(scale_vec)
            parent = prim.GetParent()
            parent_path = str(parent.GetPath()) if parent and parent.IsValid() else ""
            if parent_path and parent_path not in self._body_idx_by_path and parent_path != "/":
                parent_world_inv = xform_cache.GetLocalToWorldTransform(parent).GetInverse()
            else:
                parent_world_inv = Gf.Matrix4d(1.0)
            self._entries.append((idx, pstr, parent_path, scale_m, parent_world_inv))

    def sync(self, stage, newton_stage=None) -> bool:
        if stage is None or os.environ.get("ISAAC_RADEON_DISABLE_NEWTON_USD_SYNC", "0") == "1":
            return False
        try:
            import carb.settings

            if bool(carb.settings.get_settings().get("/app/useFabricSceneDelegate")):
                return False
        except Exception:
            pass

        ns = newton_stage
        if ns is None:
            try:
                import isaacsim.physics.newton.impl.extension as newton_ext

                ns = getattr(newton_ext, "_newton_stage", None)
            except Exception:
                return False

        if ns is None or not getattr(ns, "initialized", False) or not getattr(ns, "playing", False):
            return False
        model = getattr(ns, "model", None)
        state = getattr(ns, "state_0", None)
        body_q_arr = getattr(state, "body_q", None) if state is not None else None
        if model is None or body_q_arr is None:
            return False

        step_count = int(getattr(ns, "simulation_step_count", 0))
        step_id = (id(model), step_count)
        if step_id == self._last_step_id:
            return False

        cache_key = (id(stage), id(model))
        if cache_key != self._cache_key:
            self._build_cache(stage, model)
            self._cache_key = cache_key

        if not self._entries:
            self._last_step_id = step_id
            return False

        body_q = body_q_arr.numpy()
        n_bodies = int(len(body_q))
        if n_bodies == 0:
            return False

        from pxr import Gf, Sdf, Usd

        world_mats: dict[int, object] = {}
        for idx, _pstr, _ppath, _sm, _pinv in self._entries:
            if idx >= n_bodies:
                continue
            q = body_q[idx]
            px, py, pz, qx, qy, qz, qw = (
                float(q[0]),
                float(q[1]),
                float(q[2]),
                float(q[3]),
                float(q[4]),
                float(q[5]),
                float(q[6]),
            )
            rot = Gf.Rotation(Gf.Quatd(qw, qx, qy, qz))
            world_mats[idx] = Gf.Matrix4d(rot, Gf.Vec3d(px, py, pz))

        sess = stage.GetSessionLayer()
        updated = False
        with Usd.EditContext(stage, sess):
            for idx, pstr, parent_path, scale_m, static_parent_inv in self._entries:
                wmat = world_mats.get(idx)
                if wmat is None:
                    continue
                prim = stage.GetPrimAtPath(pstr)
                if not prim or not prim.IsValid():
                    continue
                p_idx = self._body_idx_by_path.get(parent_path)
                if p_idx is not None and p_idx in world_mats:
                    parent_inv = world_mats[p_idx].GetInverse()
                else:
                    parent_inv = static_parent_inv
                local_mat = scale_m * wmat * parent_inv
                if pstr not in self._touched_set:
                    self._touched_set.add(pstr)
                    self._touched_paths.append(pstr)
                    prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray, False).Set(
                        ["xformOp:transform"]
                    )
                xattr = prim.GetAttribute("xformOp:transform")
                if not xattr or not xattr.IsValid():
                    xattr = prim.CreateAttribute("xformOp:transform", Sdf.ValueTypeNames.Matrix4d, False)
                xattr.Set(local_mat)
                updated = True

        self._last_step_id = step_id
        return updated


class RadeonStageAutoRouteExtension(omni.ext.IExt):
    def on_startup(self, _ext_id: str) -> None:
        self._stage_sub = None
        self._timeline_sub = None
        self._update_sub = None
        self._last_key: tuple[str, int] | None = None
        self._last_storm_light_key: tuple[int, int] | None = None
        self._storm_light_dirty = True
        self._storm_light_tick = 0
        self._router = RadeonOgSensorRouter()
        self._skel_bridge = _FsdUsdSkelBridge()
        self._newton_usd_bridge = _NewtonFabricToUsdBridge()
        self._playing = False

        if os.environ.get("ISAAC_RADEON_DISABLE_AUTOROUTE", "0") == "1":
            return
        _ensure_compat_python_path()
        if os.environ.get("ISAAC_RADEON_REPLICATOR_COMPAT", "0") == "1":
            try:
                from isaac_radeon_rtx_sdg import patch_loaded_replicator_module

                patch_loaded_replicator_module()
            except Exception:
                pass
        asyncio.ensure_future(self._apply_newton_compat_async())

        # Schedule native HdRadeonPathTracer activation after viewport init (unless caller forced Storm).
        self._want_pathtracer = False
        try:
            want_pt = os.environ.get("ISAAC_RADEON_PATHTRACER", "")
            auto_pt = os.environ.get("ISAAC_RADEON_AUTO_PATHTRACER", "0") == "1"
            cli_storm = any("HdStormRendererPlugin" in str(a) for a in sys.argv)
            if want_pt == "1" or (auto_pt and want_pt != "0" and not cli_storm):
                plugin_dirs = [p for p in os.environ.get("PXR_PLUGINPATH_NAME", "").split(":") if p]
                if any((Path(d) / "libhdRadeonPathTracer.so").is_file() for d in plugin_dirs):
                    self._want_pathtracer = True
                    asyncio.ensure_future(self._activate_pathtracer_async())
        except Exception:
            pass

        ctx = omni.usd.get_context()
        if ctx is not None:
            self._stage_sub = ctx.get_stage_event_stream().create_subscription_to_pop(
                self._on_stage_event,
                name="isaac.radeon.stage.autoroute.stage",
            )
            if ctx.get_stage() is not None:
                asyncio.ensure_future(self._route_current_stage_async())

        tl = omni.timeline.get_timeline_interface()
        if tl is not None:
            self._timeline_sub = tl.get_timeline_event_stream().create_subscription_to_pop(
                self._on_timeline_event,
                name="isaac.radeon.stage.autoroute.timeline",
            )

        app = omni.kit.app.get_app()
        if app is not None:
            self._update_sub = app.get_update_event_stream().create_subscription_to_pop(
                self._on_update,
                name="isaac.radeon.stage.autoroute.update",
            )

    def on_shutdown(self) -> None:
        self._router.stop()
        self._skel_bridge.reset()
        try:
            ctx = omni.usd.get_context()
            self._newton_usd_bridge.restore(ctx.get_stage() if ctx is not None else None)
        except Exception:
            self._newton_usd_bridge.reset()
        self._stage_sub = None
        self._timeline_sub = None
        self._update_sub = None
        self._last_key = None
        self._playing = False

    def _on_stage_event(self, event) -> None:
        opened = int(omni.usd.StageEventType.OPENED)
        loaded = int(omni.usd.StageEventType.ASSETS_LOADED)
        closing = int(omni.usd.StageEventType.CLOSING)
        if event.type == closing:
            self._last_key = None
            self._playing = False
            self._router.stop()
            self._skel_bridge.reset()
            ctx = omni.usd.get_context()
            self._newton_usd_bridge.restore(ctx.get_stage() if ctx is not None else None)
            return
        if event.type in (opened, loaded):
            self._skel_bridge.reset()
            self._newton_usd_bridge.reset()
            self._storm_light_dirty = True
            asyncio.ensure_future(self._route_current_stage_async())

    def _on_timeline_event(self, event) -> None:
        play_ev = int(omni.timeline.TimelineEventType.PLAY)
        stop_ev = int(omni.timeline.TimelineEventType.STOP)
        pause_ev = int(omni.timeline.TimelineEventType.PAUSE)
        time_ev = int(omni.timeline.TimelineEventType.CURRENT_TIME_CHANGED)
        if event.type == play_ev:
            self._playing = True
            _apply_newton_radeon_compat()
            ctx = omni.usd.get_context()
            stage = ctx.get_stage() if ctx is not None else None
            if stage is not None:
                _sanitize_newton_zero_extent_colliders(stage)
                if os.environ.get("ISAAC_RADEON_AUTOROUTE_ROS2", "1") != "0":
                    self._router.start_for_stage(stage)
        elif event.type in (stop_ev, pause_ev):
            self._playing = False
            if event.type == stop_ev:
                self._router.stop()
                ctx = omni.usd.get_context()
                self._newton_usd_bridge.restore(ctx.get_stage() if ctx is not None else None)
        elif event.type == time_ev:
            try:
                ctx = omni.usd.get_context()
                stage = ctx.get_stage() if ctx is not None else None
                tl = omni.timeline.get_timeline_interface()
                if stage is not None and tl is not None:
                    self._skel_bridge.sync(stage, float(tl.get_current_time()))
            except Exception:
                pass

    def _on_update(self, _event) -> None:
        try:
            ctx = omni.usd.get_context()
            stage = ctx.get_stage() if ctx is not None else None
            tl = omni.timeline.get_timeline_interface()
            if stage is not None:
                import carb.settings

                if str(carb.settings.get_settings().get("/pxr/rendermode") or "") == "HdStormRendererPlugin":
                    self._storm_light_tick += 1
                    if self._storm_light_dirty or (self._storm_light_tick % 30 == 0):
                        lkey = (id(stage), sum(1 for _ in stage.Traverse()))
                        if lkey != self._last_storm_light_key:
                            self._last_storm_light_key = lkey
                            _normalize_storm_photometric_lights(stage)
                        self._storm_light_dirty = False
            if stage is not None and tl is not None:
                if self._skel_bridge._has_skel or self._skel_bridge._stage_id != id(stage):
                    self._skel_bridge.sync(stage, float(tl.get_current_time()))
                if self._playing and tl.is_playing():
                    self._newton_usd_bridge.sync(stage)
                    if self._router._active:
                        self._router.step(stage, float(tl.get_current_time()))
        except Exception as exc:
            carb.log_warn(f"[isaac.radeon.stage.autoroute] sensor publish tick warning: {exc}")

    async def _apply_newton_compat_async(self) -> None:
        try:
            app = omni.kit.app.get_app()
            if app is not None:
                await app.next_update_async()
            _apply_newton_radeon_compat()
        except Exception:
            pass

    async def _activate_pathtracer_async(self) -> None:
        try:
            app = omni.kit.app.get_app()
            if app is not None:
                await app.next_update_async()
                await app.next_update_async()
            import carb.settings

            s = carb.settings.get_settings()
            # Force change notification so omni.hydra.pxr switches the active viewport delegate.
            if str(s.get("/pxr/rendermode") or "") == "HdRadeonRendererPlugin":
                s.set("/pxr/rendermode", "HdStormRendererPlugin")
            s.set("/pxr/rendermode", "HdRadeonRendererPlugin")
        except Exception:
            pass

    async def _route_current_stage_async(self) -> None:
        try:
            app = omni.kit.app.get_app()
            if app is not None:
                await app.next_update_async()
            ctx = omni.usd.get_context()
            if ctx is None:
                return
            stage = ctx.get_stage()
            if stage is None:
                return

            stage_url = str(ctx.get_stage_url() or stage.GetRootLayer().identifier or "<in-memory>")
            prim_count = sum(1 for _ in stage.Traverse())
            key = (stage_url, prim_count)
            if key == self._last_key or prim_count <= 2:
                return
            self._last_key = key

            from usd_rtx_router import route_stage_in_place

            _sanitize_newton_zero_extent_colliders(stage)
            routed = route_stage_in_place(
                stage,
                disable_rtx_nodes=True,
                enable_shadows=os.environ.get("ISAAC_RADEON_DISABLE_STORM_SHADOWS", "0") != "1",
                use_session_layer=True,
                source_path=stage_url,
            )
            disabled = routed["disabled_rtx_nodes"]
            if disabled or routed["shadow_enabled_lights"]:
                summary = {
                    "stage": stage_url,
                    "native_ros2_nodes": len(routed["report"]["native_ros2_nodes"]),
                    "disabled_rtx_nodes": len(disabled),
                    "shadow_enabled_lights": routed["shadow_enabled_lights"],
                    "recommended_topics": routed["report"]["recommended_topics"],
                }
                carb.log_info(f"[isaac.radeon.stage.autoroute] {json.dumps(summary, sort_keys=True)}")
                if os.environ.get("ISAAC_RADEON_AUTOROUTE_VERBOSE", "0") == "1":
                    print("ISAAC_RADEON_STAGE_AUTOROUTE=" + json.dumps(summary, sort_keys=True), flush=True)
        except Exception as exc:
            carb.log_warn(f"[isaac.radeon.stage.autoroute] non-fatal stage inspection error: {exc}")
