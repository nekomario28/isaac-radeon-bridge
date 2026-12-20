# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD-native Replicator Synthetic Data Generation (SDG) annotator compatibility layer.

Converts zero-copy GPU AOV tensors exported from `HdRadeonPathTracer` /
`libradeon_pathtracer_engine.so` (`color`, `normal`+`ray_dist`, `albedo`, `ids`) into
`omni.replicator.core`-compatible annotator payloads on AMD Radeon GPUs without any
NVIDIA RTX / OptiX dependency:

  - `rgb` (`uint8 (H, W, 4)` RGBA)
  - `distance_to_camera` (`float32 (H, W)`)
  - `distance_to_image_plane` (`float32 (H, W)`)
  - `normals` (`float32 (H, W, 4)`)
  - `instance_id_segmentation` (`{"data": uint32 (H, W), "info": {"idToLabels": ...}}`)
  - `semantic_segmentation` (`{"data": uint32 (H, W), "info": {"idToLabels": ...}}`)
  - `bounding_box_2d_tight` (`{"data": structured ndarray, "info": {"idToLabels": ..., "bboxIds": ...}}`)
  - `bounding_box_3d` (`{"data": structured ndarray, "info": {"idToLabels": ...}}`)

Every annotator explicitly identifies `backend = "HdRadeonPathTracer-Vulkan"`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

BACKEND_ID = "HdRadeonPathTracer-Vulkan"

BBOX_2D_DTYPE = np.dtype(
    [
        ("semanticId", "<u4"),
        ("x_min", "<i4"),
        ("y_min", "<i4"),
        ("x_max", "<i4"),
        ("y_max", "<i4"),
        ("occlusionRatio", "<f4"),
    ]
)

BBOX_3D_DTYPE = np.dtype(
    [
        ("semanticId", "<u4"),
        ("x_min", "<f4"),
        ("y_min", "<f4"),
        ("z_min", "<f4"),
        ("x_max", "<f4"),
        ("y_max", "<f4"),
        ("z_max", "<f4"),
        ("transform", "<f4", (4, 4)),
        ("occlusionRatio", "<f4"),
    ]
)


@dataclass(frozen=True)
class RadeonPrimAnnotation:
    """Scene prim metadata used for Replicator semantic / 3D bbox generation."""

    prim_id: int
    prim_path: str
    semantic_label: str
    semantic_id: int
    local_aabb_min: tuple[float, float, float] = (-0.5, -0.5, -0.5)
    local_aabb_max: tuple[float, float, float] = (0.5, 0.5, 0.5)
    world_transform_4x4: np.ndarray | None = None


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach"):
        t = arr.detach()
        if getattr(t, "is_cuda", False):
            # Clone on GPU first: ROCm HIP direct D2H from VK_KHR_external_memory_fd
            # mapped buffers can fault in KFD SDMA, whereas GPU-to-GPU clone + D2H is safe.
            t = t.clone()
        return t.cpu().numpy()
    return np.asarray(arr)


def _resize_hw_nearest(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Nearest-neighbor resize for `(H, W)` or `(H, W, C)` arrays without extra dependencies."""
    src_h, src_w = int(arr.shape[0]), int(arr.shape[1])
    if src_h == target_h and src_w == target_w:
        return arr
    ys = (np.arange(target_h, dtype=np.int64) * src_h) // target_h
    xs = (np.arange(target_w, dtype=np.int64) * src_w) // target_w
    return arr[np.ix_(ys, xs)]


def linear_rgb_to_srgb_rgba_u8(color_hdr: Any) -> np.ndarray:
    """Convert linear HDR `(H, W, 3|4)` array/tensor into Replicator `uint8 (H, W, 4)` RGBA."""
    c = _to_numpy(color_hdr).astype(np.float32, copy=False)
    rgb = np.clip(np.nan_to_num(c[..., :3], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(np.maximum(rgb, 1e-7), 1.0 / 2.4) - 0.055)
    rgba = np.empty((*rgb.shape[:2], 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def ray_distance_to_image_plane(
    ray_dist: np.ndarray,
    intrinsic_3x3: np.ndarray | None = None,
    *,
    far_clip: float = 1000.0,
) -> np.ndarray:
    """Convert Euclidean ray distance `(H, W)` into planar camera-Z depth `(H, W)`."""
    h, w = ray_dist.shape[:2]
    d = ray_dist.astype(np.float32, copy=False)
    miss = (~np.isfinite(d)) | (d <= 0.0) | (d > 5.0e4) | (d > float(far_clip))
    if intrinsic_3x3 is None:
        fx = float(w)
        fy = float(h)
        cx = 0.5 * float(w)
        cy = 0.5 * float(h)
    else:
        intr = np.asarray(intrinsic_3x3, dtype=np.float32)
        fx = float(intr[0, 0]) if abs(float(intr[0, 0])) > 1e-5 else float(w)
        fy = float(intr[1, 1]) if abs(float(intr[1, 1])) > 1e-5 else float(h)
        cx = float(intr[0, 2]) if float(intr[0, 2]) > 0.0 else 0.5 * float(w)
        cy = float(intr[1, 2]) if float(intr[1, 2]) > 0.0 else 0.5 * float(h)
    xs = (np.arange(w, dtype=np.float32) + 0.5 - cx) / fx
    ys = (np.arange(h, dtype=np.float32) + 0.5 - cy) / fy
    cos_theta = 1.0 / np.sqrt(1.0 + xs[None, :] ** 2 + ys[:, None] ** 2)
    out = np.where(miss, np.float32(0.0), d * cos_theta).astype(np.float32)
    return out


class RadeonReplicatorAnnotatorAdapter:
    """Generate `omni.replicator.core`-compatible SDG annotators from Radeon Path Tracer AOVs."""

    SUPPORTED_ANNOTATORS: tuple[str, ...] = (
        "rgb",
        "distance_to_camera",
        "distance_to_image_plane",
        "normals",
        "instance_id_segmentation",
        "semantic_segmentation",
        "bounding_box_2d_tight",
        "bounding_box_3d",
    )

    def __init__(
        self,
        prims: Sequence[RadeonPrimAnnotation] = (),
        *,
        far_clip: float = 1000.0,
    ) -> None:
        self.far_clip = float(far_clip)
        self._prims_by_id: dict[int, RadeonPrimAnnotation] = {}
        self.register_prims(prims)

    def register_prims(self, prims: Sequence[RadeonPrimAnnotation]) -> None:
        for p in prims:
            self._prims_by_id[int(p.prim_id)] = p

    def update_prim_transform(self, prim_id: int, world_transform_4x4: np.ndarray) -> None:
        existing = self._prims_by_id.get(int(prim_id))
        if existing is None:
            return
        self._prims_by_id[int(prim_id)] = RadeonPrimAnnotation(
            prim_id=existing.prim_id,
            prim_path=existing.prim_path,
            semantic_label=existing.semantic_label,
            semantic_id=existing.semantic_id,
            local_aabb_min=existing.local_aabb_min,
            local_aabb_max=existing.local_aabb_max,
            world_transform_4x4=np.asarray(world_transform_4x4, dtype=np.float32).reshape(4, 4),
        )

    def get_annotators(
        self,
        *,
        color_aov: Any | None = None,
        normal_depth_aov: Any | None = None,
        ids_aov: Any | None = None,
        intrinsic_3x3: np.ndarray | None = None,
        annotators: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        requested = tuple(annotators) if annotators is not None else self.SUPPORTED_ANNOTATORS
        unknown = [name for name in requested if name not in self.SUPPORTED_ANNOTATORS]
        if unknown:
            raise ValueError(f"Unsupported Radeon Replicator annotator(s): {unknown}")

        out: dict[str, Any] = {}
        target_hw: tuple[int, int] | None = None

        if color_aov is not None:
            rgb_u8 = linear_rgb_to_srgb_rgba_u8(color_aov)
            target_hw = (int(rgb_u8.shape[0]), int(rgb_u8.shape[1]))
            if "rgb" in requested:
                out["rgb"] = {
                    "data": rgb_u8,
                    "info": {"backend": BACKEND_ID},
                }

        nd_np: np.ndarray | None = None
        if normal_depth_aov is not None and any(
            k in requested for k in ("normals", "distance_to_camera", "distance_to_image_plane")
        ):
            nd_np = _to_numpy(normal_depth_aov).astype(np.float32, copy=False)
            if target_hw is not None and nd_np.shape[:2] != target_hw:
                nd_np = _resize_hw_nearest(nd_np, target_hw[0], target_hw[1])
            ray_d = nd_np[..., 3]
            miss = (~np.isfinite(ray_d)) | (ray_d <= 0.0) | (ray_d > 5.0e4) | (ray_d > self.far_clip)
            clean_ray_d = np.where(miss, np.float32(0.0), ray_d).astype(np.float32)

            if "distance_to_camera" in requested:
                out["distance_to_camera"] = {
                    "data": clean_ray_d,
                    "info": {"backend": BACKEND_ID},
                }
            if "distance_to_image_plane" in requested:
                out["distance_to_image_plane"] = {
                    "data": ray_distance_to_image_plane(ray_d, intrinsic_3x3, far_clip=self.far_clip),
                    "info": {"backend": BACKEND_ID},
                }
            if "normals" in requested:
                n4 = np.zeros((*nd_np.shape[:2], 4), dtype=np.float32)
                n_xyz = np.nan_to_num(nd_np[..., :3], nan=0.0, posinf=0.0, neginf=0.0)
                n4[..., :3] = np.where(miss[..., None], 0.0, n_xyz)
                n4[..., 3] = np.where(miss, 0.0, 1.0)
                out["normals"] = {
                    "data": n4,
                    "info": {"backend": BACKEND_ID},
                }

        prim_ids_2d: np.ndarray | None = None
        if ids_aov is not None and any(
            k in requested
            for k in ("instance_id_segmentation", "semantic_segmentation", "bounding_box_2d_tight", "bounding_box_3d")
        ):
            ids_np = _to_numpy(ids_aov)
            prim_ids_2d = ids_np[..., 0] if ids_np.ndim == 3 else ids_np
            prim_ids_2d = prim_ids_2d.astype(np.int32, copy=False)
            if target_hw is not None and prim_ids_2d.shape[:2] != target_hw:
                prim_ids_2d = _resize_hw_nearest(prim_ids_2d, target_hw[0], target_hw[1])

        if "instance_id_segmentation" in requested and prim_ids_2d is not None:
            # Replicator convention: 0 = background, prim_id + 1 = foreground instance ID.
            inst_img = np.where(prim_ids_2d >= 0, prim_ids_2d + 1, 0).astype(np.uint32)
            id_to_labels: dict[str, str] = {"0": "BACKGROUND"}
            for pid in np.unique(prim_ids_2d):
                pid_int = int(pid)
                if pid_int < 0:
                    continue
                meta = self._prims_by_id.get(pid_int)
                id_to_labels[str(pid_int + 1)] = meta.prim_path if meta is not None else f"/World/Prim_{pid_int}"
            out["instance_id_segmentation"] = {
                "data": inst_img,
                "info": {"idToLabels": id_to_labels, "backend": BACKEND_ID},
            }

        if "semantic_segmentation" in requested and prim_ids_2d is not None:
            sem_img = np.zeros(prim_ids_2d.shape, dtype=np.uint32)
            sem_labels: dict[str, dict[str, str]] = {"0": {"class": "BACKGROUND"}}
            for pid in np.unique(prim_ids_2d):
                pid_int = int(pid)
                if pid_int < 0:
                    continue
                meta = self._prims_by_id.get(pid_int)
                sid = int(meta.semantic_id) if meta is not None else (pid_int + 1)
                slabel = meta.semantic_label if meta is not None else f"prim_{pid_int}"
                sem_img[prim_ids_2d == pid_int] = np.uint32(sid)
                sem_labels[str(sid)] = {"class": slabel}
            out["semantic_segmentation"] = {
                "data": sem_img,
                "info": {"idToLabels": sem_labels, "backend": BACKEND_ID},
            }

        if "bounding_box_2d_tight" in requested and prim_ids_2d is not None:
            rows = []
            bbox_ids: list[int] = []
            id_to_labels_2d: dict[str, dict[str, str]] = {}
            for pid in np.unique(prim_ids_2d):
                pid_int = int(pid)
                if pid_int < 0:
                    continue
                ys, xs = np.nonzero(prim_ids_2d == pid_int)
                if ys.size == 0:
                    continue
                meta = self._prims_by_id.get(pid_int)
                sid = int(meta.semantic_id) if meta is not None else (pid_int + 1)
                slabel = meta.semantic_label if meta is not None else f"prim_{pid_int}"
                x_min, x_max = int(xs.min()), int(xs.max())
                y_min, y_max = int(ys.min()), int(ys.max())
                box_area = max(1, (x_max - x_min + 1) * (y_max - y_min + 1))
                visible_ratio = float(ys.size) / float(box_area)
                occlusion = max(0.0, min(1.0, 1.0 - visible_ratio))
                rows.append((sid, x_min, y_min, x_max, y_max, occlusion))
                bbox_ids.append(pid_int)
                id_to_labels_2d[str(sid)] = {"class": slabel}
            out["bounding_box_2d_tight"] = {
                "data": np.array(rows, dtype=BBOX_2D_DTYPE),
                "info": {
                    "idToLabels": id_to_labels_2d,
                    "bboxIds": bbox_ids,
                    "backend": BACKEND_ID,
                },
            }

        if "bounding_box_3d" in requested:
            rows3d = []
            id_to_labels_3d: dict[str, dict[str, str]] = {}
            visible_pids = (
                {int(p) for p in np.unique(prim_ids_2d) if int(p) >= 0}
                if prim_ids_2d is not None
                else set(self._prims_by_id.keys())
            )
            for pid_int in sorted(visible_pids):
                meta = self._prims_by_id.get(pid_int)
                if meta is None:
                    continue
                xform = (
                    np.asarray(meta.world_transform_4x4, dtype=np.float32).reshape(4, 4)
                    if meta.world_transform_4x4 is not None
                    else np.eye(4, dtype=np.float32)
                )
                lo = meta.local_aabb_min
                hi = meta.local_aabb_max
                rows3d.append(
                    (
                        int(meta.semantic_id),
                        float(lo[0]),
                        float(lo[1]),
                        float(lo[2]),
                        float(hi[0]),
                        float(hi[1]),
                        float(hi[2]),
                        xform,
                        0.0,
                    )
                )
                id_to_labels_3d[str(meta.semantic_id)] = {"class": meta.semantic_label}
            out["bounding_box_3d"] = {
                "data": np.array(rows3d, dtype=BBOX_3D_DTYPE),
                "info": {"idToLabels": id_to_labels_3d, "backend": BACKEND_ID},
            }

        return out


__all__ = [
    "BACKEND_ID",
    "BBOX_2D_DTYPE",
    "BBOX_3D_DTYPE",
    "RadeonPrimAnnotation",
    "RadeonReplicatorAnnotatorAdapter",
    "linear_rgb_to_srgb_rgba_u8",
    "ray_distance_to_image_plane",
]
