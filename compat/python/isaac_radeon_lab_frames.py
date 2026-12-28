# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Isaac Lab on Kit + GPU PhysX under the bridge: world poses of frames mounted on moving bodies.

Isaac Lab reads the world pose of a camera (or any ``FrameView`` prim) from Fabric. With GPU PhysX the body
transforms only reach Fabric through ``/physics/fabricUseGPUInterop``, whose ``omni.cubric`` CUDA kernels do not
compile under ZLUDA (``cudaGetFuncBySymbol`` error 500, then SIGSEGV), so the bridge runs with it off. Fabric then
keeps the poses the stage was loaded with: a camera fixed in the world is right, a camera on a robot link stays
where the link was authored and renders the wrong view.

This module corrects ``FabricFrameView`` world poses with the physics state: for every prim that has a published
rigid body among its ancestors,

    pose = body_pose_now * inverse(body_pose_in_fabric) * prim_pose_in_fabric

When Fabric is up to date (interop working) the correction is the identity. Prims without a body ancestor are
returned unchanged. Disable with ``ISAAC_RADEON_LAB_BODY_FRAME_POSES=0``.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys
from typing import Any

# Compat target list covering both Isaac Lab v3.0 (isaaclab_physx) and v3.1+ (isaaclab_isaacsim).
_TARGET = "isaaclab_physx.sim.views.fabric_frame_view"
_TARGETS = frozenset({
    "isaaclab_physx.sim.views.fabric_frame_view",
    "isaaclab_isaacsim.sim.views.fabric_frame_view",
})
_STATE_ATTR = "_isaac_radeon_body_frame_state"
_NO_BODY = object()


def _enabled() -> bool:
    return os.environ.get("ISAAC_RADEON_LAB_BODY_FRAME_POSES", "1").strip().lower() not in ("0", "false", "no", "off")


def _q_conj(q):
    import torch

    return torch.cat([-q[..., :3], q[..., 3:]], dim=-1)


def _q_mul(a, b):
    import torch

    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dim=-1,
    )


def _q_rot(q, v):
    import torch

    qv, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + w * t + torch.cross(qv, t, dim=-1)


def _as_torch(proxy: Any):
    import warp as wp

    t = getattr(proxy, "torch", None)
    if t is not None and not callable(t):
        return t
    return wp.to_torch(getattr(proxy, "warp", proxy))


def _matrix_to_pose(m: Any) -> list[float]:
    """Row-vector 4x4 (pxr or usdrt Gf.Matrix4d) -> [x, y, z, qx, qy, qz, qw]."""
    from pxr import Gf

    g = Gf.Matrix4d(*[float(m[i][j]) for i in range(4) for j in range(4)])
    t = g.ExtractTranslation()
    q = g.RemoveScaleShear().ExtractRotationQuat()
    im = q.GetImaginary()
    return [float(t[0]), float(t[1]), float(t[2]), float(im[0]), float(im[1]), float(im[2]), float(q.GetReal())]


class _BodyFrameState:
    """Which published body each prim of a view rides on, and how to read that body's two poses."""

    def __init__(self, view: Any, provider: Any, body_paths: list[str | None], published: dict[str, int]) -> None:
        import torch

        self.provider = provider
        self.body_paths = body_paths
        self.mask_list = [bp is not None for bp in body_paths]
        self.index_list = [published[bp] if bp is not None else 0 for bp in body_paths]
        self.stage = view.prims[0].GetStage()
        self._rt_stage = None
        self._fabric_poses = None  # cached when the view is large
        self._torch = torch
        self._last_now = None

    def _fabric_body_poses(self):
        """Body poses as Fabric has them (falls back to the USD-authored ones)."""
        if self._fabric_poses is not None:
            return self._fabric_poses
        rows: list[list[float]] = []
        rt_stage = self._rt_stage
        if rt_stage is None:
            try:
                import usdrt
                from pxr import UsdUtils

                stage_id = UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
                rt_stage = self._rt_stage = usdrt.Usd.Stage.Attach(stage_id)
            except Exception:
                rt_stage = self._rt_stage = False
        from pxr import UsdGeom

        xform_cache = UsdGeom.XformCache()
        for bp in self.body_paths:
            if bp is None:
                rows.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
                continue
            m = None
            if rt_stage:
                try:
                    import usdrt

                    attr = usdrt.Rt.Xformable(rt_stage.GetPrimAtPath(bp)).GetFabricHierarchyWorldMatrixAttr()
                    m = attr.Get() if attr else None
                except Exception:
                    m = None
            if m is None:
                m = xform_cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(bp))
            rows.append(_matrix_to_pose(m))
        poses = self._torch.tensor(rows, dtype=self._torch.float32)
        if len(rows) > 64:  # per-call Python reads get expensive; Fabric does not change here anyway
            self._fabric_poses = poses
        return poses

    def _physics_body_poses(self):
        import warp as wp
        from isaaclab.scene_data import SceneDataFormat

        out = SceneDataFormat.Transform()
        if not self.provider.get_transforms(out) or out.transforms is None:
            return self._last_now
        all_poses = wp.to_torch(out.transforms)
        idx = self._torch.as_tensor(self.index_list, dtype=self._torch.long, device=all_poses.device)
        self._last_now = all_poses.index_select(0, idx).to(self._torch.float32)
        return self._last_now


def _build_state(view: Any) -> Any:
    """None: physics not ready yet (ask again); _NO_BODY: nothing to correct; else a _BodyFrameState."""
    try:
        from isaaclab.sim import SimulationContext

        sim = SimulationContext.instance()
        provider = sim.get_scene_data_provider() if sim is not None else None
        paths = list(provider.backend.transform_paths) if provider is not None else []
    except Exception:
        return None
    if not paths:
        return None
    published = {p: i for i, p in enumerate(paths) if p is not None}
    body_paths: list[str | None] = []
    for prim in view.prims:
        found = None
        parent = prim.GetParent()
        while parent and parent.IsValid() and not parent.IsPseudoRoot():
            if str(parent.GetPath()) in published:
                found = str(parent.GetPath())
                break
            parent = parent.GetParent()
        body_paths.append(found)
    if not any(bp is not None for bp in body_paths):
        return _NO_BODY
    return _BodyFrameState(view, provider, body_paths, published)


def _patch(module: Any) -> None:
    cls = getattr(module, "FabricFrameView", None)
    if cls is None or getattr(cls, "_isaac_radeon_body_frame_poses", False):
        return
    orig = cls._get_world_poses_impl

    def _get_world_poses_impl(self: Any, indices: Any = None):
        if not _enabled():
            return orig(self, indices)
        state = getattr(self, _STATE_ATTR, None)
        if state is None:
            try:
                state = _build_state(self)
            except Exception:
                state = None
            if state is not None:
                setattr(self, _STATE_ATTR, state)
        if state is None or state is _NO_BODY:
            return orig(self, indices)
        try:
            import torch
            import warp as wp

            pos_all, quat_all = orig(self, None)
            p_c, q_c = _as_torch(pos_all), _as_torch(quat_all)
            now = state._physics_body_poses()
            if now is None:
                return orig(self, indices)
            dev = p_c.device
            now = now.to(dev)
            was = state._fabric_body_poses().to(dev)
            mask = torch.as_tensor(state.mask_list, dtype=torch.bool, device=dev)[:, None]
            q_was_inv = _q_conj(was[:, 3:])
            p_rel = _q_rot(q_was_inv, p_c - was[:, :3])
            q_rel = _q_mul(q_was_inv, q_c)
            p = torch.where(mask, now[:, :3] + _q_rot(now[:, 3:], p_rel), p_c)
            q = torch.where(mask, _q_mul(now[:, 3:], q_rel), q_c)
            if indices is not None and not (isinstance(indices, slice) and indices == slice(None)):
                idx = wp.to_torch(self._resolve_indices_wp(indices)).to(dev).long()
                p, q = p.index_select(0, idx), q.index_select(0, idx)
            proxy = type(pos_all)
            return (
                proxy(wp.from_torch(p.contiguous().clone(), dtype=wp.float32)),
                proxy(wp.from_torch(q.contiguous().clone(), dtype=wp.float32)),
            )
        except Exception as exc:  # never break the simulation over a pose correction
            if not getattr(cls, "_isaac_radeon_body_frame_warned", False):
                cls._isaac_radeon_body_frame_warned = True
                print(f"[isaac-radeon] body-mounted frame pose correction failed, using Fabric poses: {exc!r}", flush=True)
            return orig(self, indices)

    cls._get_world_poses_impl = _get_world_poses_impl
    cls._isaac_radeon_body_frame_poses = True


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._wrapped, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        try:
            _patch(module)
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._active = False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in _TARGETS or self._active:
            return None
        self._active = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._active = False
        if spec is None or spec.loader is None or isinstance(spec.loader, _PostImportLoader):
            return spec
        spec.loader = _PostImportLoader(spec.loader)
        return spec


def install() -> None:
    """Patch ``FabricFrameView`` now if Isaac Lab already imported it, otherwise as soon as it does."""
    for mod_name in _TARGETS:
        if mod_name in sys.modules:
            _patch(sys.modules[mod_name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
