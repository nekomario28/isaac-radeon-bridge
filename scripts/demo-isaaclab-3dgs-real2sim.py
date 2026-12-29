#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Real-to-Sim Full-Room Photogrammetry 3DGS (.ply/.splat) + Kitless Isaac Lab Franka Panda Demo.

Default scene (`--scene bonsai-room`) auto-downloads & caches the authentic full-room Inria
degree-3 SH `bonsai/point_cloud/iteration_7000/point_cloud.ply` (274 MB, ~1.06M Gaussians,
exact COLMAP frame matching `bonsai/cameras.json`) under gitignored `.dev-runs/3dgs-scans/`.

Also supports:
  - `--scene counter-room` (Mip-NeRF 360 full-room kitchen counter scan)
  - `--scene bonsai-mini` (isolated 273k-splat `bonsai.ply` prop)
  - `--ply /path/to/custom.ply|.splat` (any user 3DGS scan)

Uses invisible Newton physics colliders (`Table`, `GroundPlane` with `visible=False` +
`ISAAC_RADEON_PT_USD_VISIBILITY=1`) so 100% of the real scanned room, wooden table /
purple knitted tablecloth, chairs, road bike, piano, sunlit window, and LEGO bonsai fill
the entire 1280x720 frame beneath the physical ray-traced Franka Panda arm and USD cubes.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPAT_PY = REPO_ROOT / "compat" / "python"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(COMPAT_PY) not in sys.path:
    sys.path.insert(0, str(COMPAT_PY))

SCENE_PRESETS: dict[str, dict[str, str]] = {
    "bonsai-room": {
        "ply_url": "https://huggingface.co/datasets/dylanebert/3dgs/resolve/main/bonsai/point_cloud/iteration_7000/point_cloud.ply",
        "ply_name": "bonsai_room_7k.ply",
        "cam_url": "https://huggingface.co/datasets/dylanebert/3dgs/resolve/main/bonsai/cameras.json",
        "cam_name": "cameras.json",
    },
    "counter-room": {
        "ply_url": "https://huggingface.co/datasets/adyingfish/3dgs/resolve/main/data/counter/point_cloud/iteration_7000/point_cloud.ply",
        "ply_name": "counter_room_7k.ply",
        "cam_url": "https://huggingface.co/datasets/adyingfish/3dgs/resolve/main/data/counter/cameras.json",
        "cam_name": "counter_cameras.json",
    },
    "bonsai-mini": {
        "ply_url": "https://huggingface.co/spaces/dylanebert/model3dgs-example/resolve/main/bonsai.ply",
        "ply_name": "bonsai.ply",
        "cam_url": "https://huggingface.co/datasets/dylanebert/3dgs/resolve/main/bonsai/cameras.json",
        "cam_name": "cameras.json",
    },
}

DEFAULT_SCAN_DIR = REPO_ROOT / ".dev-runs" / "3dgs-scans"

ARTIFACT_DIR = Path(
    "/home/yuu/.t3/userdata/providers/antigravity/"
    "7be9b928ae8cba283f02640839db79b9ad29c4740201527659e873129d9e1991/"
    "antigravity-acp/brain/26ea0bae-86d8-4cca-b7fd-61709497a024"
)
DEFAULT_HERO_PNG = ARTIFACT_DIR / "v10_real2sim_3dgs_franka_hero.png"
DEFAULT_SHEET_PNG = ARTIFACT_DIR / "v10_real2sim_3dgs_franka_sheet.png"
DEFAULT_VIDEO_MP4 = ARTIFACT_DIR / "v10_real2sim_3dgs_franka_rx7800xt.mp4"

TABLE_TOP_Z = 0.42
FLANGE_THICKNESS = 0.012
ROBOT_BASE_Z = TABLE_TOP_Z + FLANGE_THICKNESS
CUBE_SIZE = 0.05
CUBE_REST_Z = TABLE_TOP_Z + 0.5 * CUBE_SIZE


def _download_if_missing(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[3dgs-sim] Downloading {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "isaac-radeon-bridge/0.10"})
    with urllib.request.urlopen(req, timeout=240) as resp, tmp.open("wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dst)
    return dst


def _build_balanced_room_ply(
    src_ply: Path,
    cameras_json: Path | None,
    *,
    max_splats: int = 240000,
    min_opacity: float = 0.02,
    scene: str = "bonsai-room",
) -> Path:
    """Create & cache a foreground-balanced `.ply` subset so both table/bonsai & 360 room stay crisp.

    Standard raw-volume sorting over-selects large wall/floor splats and starves the dense, tiny
    tabletop/bonsai Gaussians. Weighting near-center Gaussians higher keeps ~100k crisp foreground
    splats plus ~140k full-room splats for lush, hole-free real-to-sim rendering at 150+ FPS.
    """
    from radeon_3dgs import estimate_colmap_zup_euler_deg, load_3dgs_file, save_3dgs_ply

    if max_splats <= 0:
        return src_ply
    cache_ply = DEFAULT_SCAN_DIR / f"{src_ply.stem}_fg{max_splats // 1000}k.ply"
    if cache_ply.is_file() and cache_ply.stat().st_mtime >= src_ply.stat().st_mtime:
        return cache_ply

    raw = load_3dgs_file(src_ply, min_opacity=min_opacity)
    if raw["count"] <= max_splats:
        return src_ply

    pos = raw["positions"]
    op = raw["opacities"]
    sc = raw["scales"]
    if cameras_json is not None and cameras_json.is_file() and scene != "bonsai-mini":
        _, center = estimate_colmap_zup_euler_deg(cameras_json)
    else:
        center = np.median(pos, axis=0)

    dist = np.linalg.norm(pos - center[None, :], axis=-1)
    fg_boost = np.where(dist < 1.85, 3.6, 1.0 / (1.0 + 0.07 * np.maximum(dist - 1.85, 0.0) ** 2))
    score = op * np.cbrt(np.prod(np.minimum(sc, 0.12), axis=-1)) * fg_boost
    order = np.argsort(-score)[:max_splats]

    sh1 = raw["sh1_coeffs"][order] if raw["sh1_coeffs"] is not None else None
    save_3dgs_ply(
        cache_ply,
        pos[order],
        op[order],
        raw["quats_xyzw"][order],
        sc[order],
        raw["colors_linear"][order],
        sh1,
    )
    print(
        f"[3dgs-sim] Cached foreground-balanced {max_splats:,} splats -> {cache_ply.name} "
        f"(fg<1.85m={int((dist[order] < 1.85).sum()):,}, room={int((dist[order] >= 1.85).sum()):,})",
        flush=True,
    )
    return cache_ply


def _fit_table_plane_ransac(
    pts: np.ndarray,
    *,
    up_axis: int = 2,
    up_sign: float = 1.0,
    thresh: float = 0.025,
    iters: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a robust tabletop plane normal (oriented toward `up_sign * e_up_axis`) and centroid."""
    rng = np.random.default_rng(0)
    best_in: np.ndarray | None = None
    for _ in range(iters):
        idx = rng.choice(pts.shape[0], 3, replace=False)
        n = np.cross(pts[idx[1]] - pts[idx[0]], pts[idx[2]] - pts[idx[0]])
        ln = float(np.linalg.norm(n))
        if ln < 1e-6:
            continue
        n /= ln
        if n[up_axis] * up_sign < 0.0:
            n = -n
        if n[up_axis] * up_sign < 0.78:
            continue
        d = -float(np.dot(n, pts[idx[0]]))
        inl = np.abs(pts @ n + d) < thresh
        if best_in is None or int(inl.sum()) > int(best_in.sum()):
            best_in = inl
    pi = pts[best_in] if best_in is not None else pts
    center = pi.mean(axis=0)
    _, _, vt = np.linalg.svd(pi - center, full_matrices=False)
    n_up = vt[-1]
    if n_up[up_axis] * up_sign < 0.0:
        n_up = -n_up
    return n_up, center


def _rodrigues_to_zup(n_up: np.ndarray) -> np.ndarray:
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(n_up, target)
    c = float(np.dot(n_up, target))
    s = float(np.linalg.norm(v))
    if s < 1e-8:
        return np.eye(3, dtype=np.float64) if c > 0.0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _estimate_scene_alignment(
    ply_path: Path,
    cameras_json: Path | None,
    *,
    scene: str,
    target_table_xy: tuple[float, float],
    target_table_z: float,
    scale: float,
    yaw_deg: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Level full-room COLMAP scans (or isolated bonsai-mini) onto Z-up `z = target_table_z`."""
    from radeon_3dgs import (
        _euler_xyz_to_rotmat_and_quat,
        _rotmat_to_euler_xyz_deg,
        estimate_colmap_zup_euler_deg,
        load_3dgs_file,
        transform_gaussians,
    )

    raw = load_3dgs_file(ply_path, min_opacity=0.05)
    p = raw["positions"]
    op = raw["opacities"]
    sc = raw["scales"].max(axis=-1)
    col = raw["colors_linear"]

    yr = math.radians(float(yaw_deg))
    Rz = np.array(
        [[math.cos(yr), -math.sin(yr), 0.0], [math.sin(yr), math.cos(yr), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    if scene == "bonsai-mini" or cameras_json is None or not cameras_json.is_file():
        m_tbl = (op > 0.45) & (sc < 0.03) & (p[:, 1] > 0.70) & (p[:, 1] < 1.15)
        pt = p[m_tbl] if int(m_tbl.sum()) >= 100 else p
        n_up, center_tbl = _fit_table_plane_ransac(pt, up_axis=1, up_sign=-1.0)
        R_total = Rz @ _rodrigues_to_zup(n_up)
        euler_deg = _rotmat_to_euler_xyz_deg(R_total)
        rc = (R_total @ center_tbl) * float(scale)
        pos = (float(target_table_xy[0] - rc[0]), float(target_table_xy[1] - rc[1]), float(target_table_z - rc[2]))
        return euler_deg, pos

    # 1. Exact COLMAP cameras.json up-axis leveling
    euler0, cam_center = estimate_colmap_zup_euler_deg(cameras_json, yaw_deg=0.0)
    R0, _ = _euler_xyz_to_rotmat_and_quat(euler0)
    xf0 = transform_gaussians(raw, rot_deg=euler0, scale=1.0)
    p0 = xf0["positions"]
    rc0 = R0 @ cam_center
    rxy = np.linalg.norm(p0[:, :2] - rc0[None, :2], axis=-1)

    # 2. Refine tabletop plane strictly in Z-up around the camera look-at center
    if scene == "bonsai-room":
        # Match purple knitted tablecloth top surface right beneath the LEGO bonsai
        m_tbl = (col[:, 2] > col[:, 1] * 1.15) & (rxy < 1.3) & (op > 0.35) & (p0[:, 2] > rc0[2] - 0.65) & (p0[:, 2] < rc0[2] - 0.15)
    else:
        # Generic horizontal peak near camera center (e.g. counter-room)
        m_near = (rxy < 1.8) & (op > 0.35) & (sc < 0.06)
        hist, edges = np.histogram(p0[m_near, 2], bins=40, range=(rc0[2] - 1.2, rc0[2] + 0.8))
        mx = int(hist.argmax())
        z_pk = 0.5 * (edges[mx] + edges[mx + 1])
        m_tbl = m_near & (np.abs(p0[:, 2] - z_pk) < 0.14)

    pt = p0[m_tbl]
    if pt.shape[0] >= 120:
        n_ref, c_ref = _fit_table_plane_ransac(pt, up_axis=2, up_sign=1.0)
        R_ref = _rodrigues_to_zup(n_ref)
        R_total = Rz @ R_ref @ R0
        # Map tabletop centroid back into original raw space
        center_tbl = R0.T @ c_ref
    else:
        R_total = Rz @ R0
        center_tbl = cam_center

    euler_deg = _rotmat_to_euler_xyz_deg(R_total)
    rc = (R_total @ center_tbl) * float(scale)
    pos = (
        float(target_table_xy[0] - rc[0]),
        float(target_table_xy[1] - rc[1]),
        float(target_table_z - rc[2]),
    )
    return euler_deg, pos


def _look_at_quat_xyzw_world(eye: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[float, float, float, float]:
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - e
    fwd /= np.linalg.norm(fwd)
    left = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), fwd)
    left /= np.linalg.norm(left)
    up = np.cross(fwd, left)
    r = np.column_stack([fwd, left, up])
    tr = float(np.trace(r))
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        qw, qx, qy, qz = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        qw, qx, qy, qz = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        qw, qx, qy, qz = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        qw, qx, qy, qz = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    return (float(qx), float(qy), float(qz), float(qw))


def _look_at_glsl_zup_batch(
    eyes: np.ndarray,
    targets: np.ndarray,
    ups: np.ndarray,
    width: int,
    height: int,
    fovy_deg: float = 56.0,
    near: float = 0.03,
    far: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e = np.asarray(eyes, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    up_hint = np.asarray(ups, dtype=np.float64)
    n = int(e.shape[0])

    fwd = t - e
    fwd /= np.maximum(np.linalg.norm(fwd, axis=-1, keepdims=True), 1e-8)
    right = np.cross(fwd, up_hint)
    r_norm = np.linalg.norm(right, axis=-1, keepdims=True)
    alt_up = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n, 3))
    alt_r = np.cross(fwd, alt_up)
    alt_n = np.linalg.norm(alt_r, axis=-1, keepdims=True)
    alt_r2 = np.cross(fwd, np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float64), (n, 3)))
    alt_r = np.where(alt_n > 1e-6, alt_r, alt_r2)
    right = np.where(r_norm > 1e-6, right, alt_r)
    right /= np.maximum(np.linalg.norm(right, axis=-1, keepdims=True), 1e-8)
    u = np.cross(right, fwd)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)

    rot_c2w = np.stack([right, u, -fwd], axis=-1)
    c2w = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    c2w[:, :3, :3] = rot_c2w
    c2w[:, :3, 3] = e
    rot_t = np.swapaxes(rot_c2w, 1, 2)
    w2c = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    w2c[:, :3, :3] = rot_t
    w2c[:, :3, 3] = -np.einsum("nij,nj->ni", rot_t, e)

    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    aspect = float(width) / float(height)
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -(2.0 * far * near) / (far - near)
    proj[3, 2] = -1.0
    inv_p = np.linalg.inv(proj)

    inv_vs = np.ascontiguousarray(np.swapaxes(c2w, 1, 2), dtype=np.float32).reshape(n, 16)
    inv_ps = np.ascontiguousarray(np.broadcast_to(inv_p.T, (n, 4, 4)), dtype=np.float32).reshape(n, 16)
    vps = np.ascontiguousarray(np.swapaxes(proj @ w2c, 1, 2), dtype=np.float32).reshape(n, 16)
    return inv_vs, inv_ps, vps


def _load_font(size: int):
    from PIL import ImageFont

    for fp in (
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Medium.ttf",
    ):
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _composite_overlay(
    frame_rgb: np.ndarray,
    *,
    title: str,
    subtitle: str,
    wrist_rgb: np.ndarray | None = None,
    lifted: bool = False,
) -> np.ndarray:
    from PIL import Image, ImageDraw

    im = Image.fromarray(frame_rgb)
    dr = ImageDraw.Draw(im, "RGBA")
    f_t = _load_font(20)
    f_s = _load_font(14)
    f_pip = _load_font(13)

    if wrist_rgb is not None:
        pip_sz = 196
        px = im.width - pip_sz - 20
        py = 20
        pip = Image.fromarray(wrist_rgb).resize((pip_sz, pip_sz), Image.Resampling.BILINEAR)
        dr.rectangle([px - 3, py - 3, px + pip_sz + 3, py + pip_sz + 26], fill=(10, 12, 18, 220))
        im.paste(pip, (px, py))
        dr.text((px + 10, py + pip_sz + 5), "Wrist Cam (3DGS Batch)", font=f_pip, fill=(224, 232, 248, 255))

    bar_h = 62
    y0 = im.height - bar_h
    dr.rectangle([0, y0, im.width, im.height], fill=(8, 10, 16, 205))
    dr.rectangle([0, y0, im.width, y0 + 2], fill=(52, 211, 153, 245) if lifted else (239, 68, 68, 245))
    dr.text((20, y0 + 10), title, font=f_t, fill=(246, 249, 255, 255))
    dr.text((20, y0 + 36), subtitle, font=f_s, fill=(190, 205, 226, 255))
    return np.asarray(im, dtype=np.uint8)


def _save_contact_sheet(
    panels: list[tuple[str, np.ndarray]],
    out_path: Path,
    *,
    cell_w: int = 640,
    cell_h: int = 360,
) -> None:
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (cell_w * 2, cell_h * 2), (10, 12, 18))
    dr = ImageDraw.Draw(sheet, "RGBA")
    f_lbl = _load_font(16)
    for idx, (label, img_arr) in enumerate(panels[:4]):
        im = Image.fromarray(img_arr).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        ox = (idx % 2) * cell_w
        oy = (idx // 2) * cell_h
        sheet.paste(im, (ox, oy))
        dr.rectangle([ox + 10, oy + 10, ox + 10 + max(180, len(label) * 10), oy + 38], fill=(8, 10, 16, 210))
        dr.text((ox + 18, oy + 15), label, font=f_lbl, fill=(244, 248, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-to-Sim Full-Room 3DGS + Isaac Lab Franka Panda demo")
    parser.add_argument("--scene", choices=tuple(SCENE_PRESETS.keys()), default="bonsai-room")
    parser.add_argument("--ply", type=Path, default=None, help="Override with custom .ply or .splat path")
    parser.add_argument("--cameras-json", type=Path, default=None)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--max-splats", type=int, default=240000)
    parser.add_argument("--scale", type=float, default=0.58)
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    parser.add_argument("--exposure-scale", type=float, default=1.35)
    parser.add_argument("--table-x", type=float, default=0.26)
    parser.add_argument("--table-y", type=float, default=0.34)
    parser.add_argument("--table-z-offset", type=float, default=-0.004)
    parser.add_argument("--eye", type=float, nargs=3, default=[1.02, -1.42, 1.22])
    parser.add_argument("--target", type=float, nargs=3, default=[0.24, 0.24, 0.68])
    parser.add_argument("--focal-mm", type=float, default=17.5)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--hero-out", type=Path, default=DEFAULT_HERO_PNG)
    parser.add_argument("--sheet-out", type=Path, default=DEFAULT_SHEET_PNG)
    parser.add_argument("--video-out", type=Path, default=DEFAULT_VIDEO_MP4)
    parser.add_argument(
        "--dynamic-gs-object",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Attach a compact cropped real-world mini-bonsai 3DGS object (group_id=1) to RedCube.",
    )
    args = parser.parse_args()

    preset = SCENE_PRESETS[args.scene]
    if args.ply is None:
        src_ply = _download_if_missing(preset["ply_url"], DEFAULT_SCAN_DIR / preset["ply_name"])
    else:
        src_ply = args.ply
    if args.cameras_json is None:
        cam_json = _download_if_missing(preset["cam_url"], DEFAULT_SCAN_DIR / preset["cam_name"])
    else:
        cam_json = args.cameras_json

    if not src_ply.is_file():
        raise FileNotFoundError(f"3DGS file not found: {src_ply}")

    rot_deg, gs_pos = _estimate_scene_alignment(
        src_ply,
        cam_json if cam_json.is_file() else None,
        scene=args.scene,
        target_table_xy=(args.table_x, args.table_y),
        target_table_z=TABLE_TOP_Z + args.table_z_offset,
        scale=args.scale,
        yaw_deg=args.yaw_deg,
    )
    active_ply = _build_balanced_room_ply(
        src_ply,
        cam_json if cam_json.is_file() else None,
        max_splats=args.max_splats,
        min_opacity=0.02,
        scene=args.scene,
    )
    print(
        f"[3dgs-sim] scene={args.scene} ply={active_ply.name} rot_deg=({rot_deg[0]:.2f}, {rot_deg[1]:.2f}, {rot_deg[2]:.2f}) "
        f"pos=({gs_pos[0]:.3f}, {gs_pos[1]:.3f}, {gs_pos[2]:.3f}) scale={args.scale:.3f} exp={args.exposure_scale:.2f}",
        flush=True,
    )

    os.environ["ISAAC_RADEON_RENDERER"] = "pathtracer"
    os.environ["ISAAC_RADEON_PT_USD_VISIBILITY"] = "1"
    os.environ.setdefault("ISAAC_RADEON_PT_DENOISER", "wmma-rr")

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import TiledCameraCfg
    from isaaclab.sim import RigidBodyMaterialCfg, SimulationCfg, SimulationContext
    from isaaclab.utils import clone, configclass, replace
    from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
    from compat.isaaclab_radeon_renderer import RadeonPathTracerRendererCfg
    from rpt_primitives import RptLightDesc
    from vla_demo.video_io import open_video_writer

    cam_eye = tuple(float(v) for v in args.eye)
    cam_tgt = tuple(float(v) for v in args.target)
    cam_quat = _look_at_quat_xyzw_world(cam_eye, cam_tgt)

    robot_cfg = clone(FRANKA_PANDA_HIGH_PD_CFG)
    robot_cfg.spawn.variants = {"Physics": "mujoco", "Colliders": "gripper_only"}
    robot_cfg.init_state.pos = (0.0, 0.0, ROBOT_BASE_Z)
    robot_cfg.init_state.joint_pos = {
        "panda_joint1": 0.0,
        "panda_joint2": -0.35,
        "panda_joint3": 0.0,
        "panda_joint4": -2.15,
        "panda_joint5": 0.0,
        "panda_joint6": 1.80,
        "panda_joint7": 0.785,
        "panda_finger_joint.*": 0.04,
    }
    robot_cfg.actuators = {
        "panda_arm": replace(
            FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_arm"],
            actuator_velocity_limit={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
            stiffness=1600.0,
            damping=80.0,
        ),
        "panda_hand": replace(
            FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_hand"],
            joint_names_expr=["panda_finger_joint1"],
            joint_effort_limit=200.0,
            stiffness=2000.0,
            damping=80.0,
        ),
        "panda_finger2_passive": replace(
            FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_finger2_passive"],
            joint_names_expr=["panda_finger_joint2"],
            joint_effort_limit=200.0,
            stiffness=2000.0,
            damping=80.0,
        ),
    }

    red_init_xy = (0.38, -0.10)
    blue_init_xy = (0.56, -0.08)

    @configclass
    class Real2SimSceneCfg(InteractiveSceneCfg):
        # Invisible physics colliders: 100% of the real scanned room & wooden/knitted table stay visible!
        ground = AssetBaseCfg(
            prim_path="/World/Ground",
            spawn=sim_utils.GroundPlaneCfg(visible=False),
        )
        table = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(
                size=(1.60, 1.60, TABLE_TOP_Z),
                visible=False,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                physics_material=RigidBodyMaterialCfg(static_friction=1.2, dynamic_friction=1.2),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.30, 0.24, 0.5 * TABLE_TOP_Z)),
        )
        # Compact anodized steel mounting flange bolting Franka Panda directly onto the real scanned table
        mount_flange = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/MountFlange",
            spawn=sim_utils.CuboidCfg(
                size=(0.22, 0.22, FLANGE_THICKNESS),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.11, 0.12, 0.15), roughness=0.30, metallic=0.85),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, TABLE_TOP_Z + 0.5 * FLANGE_THICKNESS)),
        )
        red_cube = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/RedCube",
            spawn=sim_utils.CuboidCfg(
                size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
                visible=not bool(args.dynamic_gs_object),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=0.08),
                physics_material=RigidBodyMaterialCfg(static_friction=1.6, dynamic_friction=1.6),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.90, 0.12, 0.12), roughness=0.16),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(red_init_xy[0], red_init_xy[1], CUBE_REST_Z)),
        )
        blue_cube = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/BlueCube",
            spawn=sim_utils.CuboidCfg(
                size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=0.08),
                physics_material=RigidBodyMaterialCfg(static_friction=1.6, dynamic_friction=1.6),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.34, 0.90), roughness=0.16),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(blue_init_xy[0], blue_init_xy[1], CUBE_REST_Z)),
        )
        robot: ArticulationCfg = replace(robot_cfg, prim_path="{ENV_REGEX_NS}/Robot")
        hero_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/HeroCam",
            offset=TiledCameraCfg.OffsetCfg(pos=cam_eye, rot=cam_quat, convention="world"),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=float(args.focal_mm), horizontal_aperture=24.0),
            width=int(args.width),
            height=int(args.height),
            renderer_cfg=RadeonPathTracerRendererCfg(
                samples_per_frame=1,
                max_bounces=4,
                render_scale=0.5,
                denoiser_mode="wmma-rr",
                temporal_history=True,
                radiance_cache="on",
                exposure=1.0,
                gaussian_ply_path=str(active_ply),
                gaussian_pos=gs_pos,
                gaussian_rot_deg=rot_deg,
                gaussian_scale=float(args.scale),
                gaussian_min_opacity=0.02,
                gaussian_exposure_scale=float(args.exposure_scale),
                gaussian_shadow_strength=0.60,
                gaussian_ao_strength=0.45,
                gaussian_ao_radius=0.22,
                gaussian_objects=(
                    (
                        {
                            "body_name": "RedCube",
                            "ply_path": str(DEFAULT_SCAN_DIR / "bonsai_obj_10k.ply"),
                            "scale": 1.0,
                            "pos_offset": (0.0, 0.0, 0.025),
                            "rot_deg": (0.0, 0.0, 0.0),
                            "max_splats": 10000,
                            "center_to_origin": False,
                            "crop_bounds": None,
                        },
                    )
                    if (args.dynamic_gs_object and (DEFAULT_SCAN_DIR / "bonsai_obj_10k.ply").is_file())
                    else ()
                ),
            ),
        )

    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=4,
        device="cuda:0",
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(solver="newton", integrator="implicitfast", use_mujoco_contacts=False),
            collision_cfg=NewtonCollisionPipelineCfg(rigid_contact_max=50000),
            default_shape_cfg=NewtonShapeCfg(),
            num_substeps=2,
            use_cuda_graph=True,
            load_visual_shapes=True,
        ),
    )
    sim = SimulationContext(sim_cfg)
    scene = InteractiveScene(Real2SimSceneCfg(num_envs=1, env_spacing=6.0, replicate_physics=True))
    sim.reset()

    robot = scene["robot"]
    red_cube = scene["red_cube"]
    cam = scene["hero_cam"]
    renderer = cam._renderer
    assert renderer.gaussian_count > 100000, f"Expected full-room 3DGS scan (>100k splats), got {renderer.gaussian_count}"

    # Warm sunlit indoor lighting harmonizing with the real room window & tungsten key
    key = RptLightDesc()
    d = np.array([0.48, -0.50, 0.72], dtype=np.float32)
    d /= np.linalg.norm(d)
    key.pos_dir[:] = d.tolist()
    key.type = 0.0
    key.color[:] = [1.0, 0.94, 0.84]
    key.intensity = 2.85
    key.size_params[:] = [0.06, 0.0, 0.0, 1.0]

    fill = RptLightDesc()
    d2 = np.array([-0.60, 0.35, 0.72], dtype=np.float32)
    d2 /= np.linalg.norm(d2)
    fill.pos_dir[:] = d2.tolist()
    fill.type = 0.0
    fill.color[:] = [0.80, 0.87, 1.0]
    fill.intensity = 1.05
    fill.size_params[:] = [0.18, 0.0, 0.0, 1.0]
    renderer.randomize_lighting(dome_tint=(0.08, 0.08, 0.10), lights=[key, fill])

    if args.profile and hasattr(renderer._lib, "rpt_set_profile_enabled"):
        renderer._lib.rpt_set_profile_enabled(renderer._engine, 1)

    hand_body_idx = robot.find_bodies("panda_hand")[0][0]
    left_finger_idx = robot.find_bodies("panda_leftfinger")[0][0]
    right_finger_idx = robot.find_bodies("panda_rightfinger")[0][0]
    arm_joint_ids = robot.find_joints("panda_joint.*")[0]
    finger_joint_ids = robot.find_joints("panda_finger_joint.*")[0]
    ik = DifferentialIKController(
        DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        num_envs=1,
        device="cuda:0",
    )

    def _set_joint_pos_target(q_tgt: torch.Tensor) -> None:
        actuators = getattr(robot, "actuators", None)
        tc = getattr(actuators, "target_command", None) if actuators is not None else None
        if tc is not None and hasattr(tc, "set_position_index"):
            tc.set_position_index(value=q_tgt)
        else:
            robot.set_joint_position_target(q_tgt)

    home_q = robot.data.default_joint_pos.torch.clone()
    robot.write_joint_state_to_sim_index(position=home_q, velocity=torch.zeros_like(home_q))
    _set_joint_pos_target(home_q)
    for _ in range(8):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=sim.cfg.dt)

    env_origins = scene.env_origins.clone()
    down_quat_w = robot.data.body_quat_w.torch[:, hand_body_idx, :].clone()

    # Warm-up render
    sim.render()
    cam.update(dt=sim.cfg.dt * 4)
    hero_rgb0 = cam.data.output["rgb"].torch[0].detach().cpu().numpy().copy()

    if args.preview_only:
        args.hero_out.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        Image.fromarray(hero_rgb0).save(args.hero_out)
        print(f"[3dgs-sim] PREVIEW_SAVED={args.hero_out} splats={renderer.gaussian_count}", flush=True)
        if args.profile and hasattr(renderer._lib, "rpt_get_pass_timings_json"):
            buf = ctypes.create_string_buffer(4096)
            if renderer._lib.rpt_get_pass_timings_json(renderer._engine, buf, len(buf)):
                print("GPU_PROFILE=" + buf.value.decode("utf-8", errors="replace"), flush=True)
        renderer.close()
        sim.clear_instance()
        return 0

    def _render_multiview_top_wrist(tile_sz: int = 256, spp: int = 4) -> tuple[np.ndarray, np.ndarray]:
        from compat.radeon_renderer.geometry_camera import quat_xyzw_to_rotmat

        hand_w = robot.data.body_pos_w.torch[:, hand_body_idx, :].detach().cpu().numpy()[0]
        hand_q = robot.data.body_quat_w.torch[:, hand_body_idx, :].detach().cpu().numpy()
        rot_h = quat_xyzw_to_rotmat(hand_q)[0]
        palm_norm = rot_h[:, 0]
        down_dir = rot_h[:, 2]

        eyes = np.stack([
            np.asarray([0.84, -0.52, 0.96], dtype=np.float64),
            (hand_w + 0.062 * palm_norm + 0.015 * down_dir).astype(np.float64),
        ], axis=0)
        targets = np.stack([
            np.asarray([0.32, 0.14, 0.50], dtype=np.float64),
            (hand_w + 0.145 * down_dir).astype(np.float64),
        ], axis=0)
        ups = np.stack([
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            (-palm_norm).astype(np.float64),
        ], axis=0)
        inv_vs, inv_ps, vps = _look_at_glsl_zup_batch(eyes, targets, ups, tile_sz, tile_sz, fovy_deg=58.0)
        c_cols = ctypes.c_uint32(1)
        c_rows = ctypes.c_uint32(1)
        renderer._lib.rpt_reset_accumulation(renderer._engine, 1)
        ok = renderer._lib.rpt_render_batch(
            renderer._engine,
            tile_sz,
            tile_sz,
            2,
            inv_vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inv_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(spp),
            4,
            1.0,
            1,
            1,
            0,
            ctypes.byref(c_cols),
            ctypes.byref(c_rows),
        )
        assert ok == 1, "rpt_render_batch failed for Top + Wrist 3DGS cameras"
        ac, ar = int(c_cols.value), int(c_rows.value)
        aw, ah = ac * tile_sz, ar * tile_sz
        atlas_t = renderer._get_mapped_aov(aw, ah, "color").as_torch_tensor()
        if int(atlas_t.shape[0]) != ah or int(atlas_t.shape[1]) != aw:
            atlas_t = renderer._resize_aov_hwc(atlas_t, ah, aw, mode="bilinear")
        c_dim = atlas_t.shape[-1]
        tiles = (
            atlas_t.reshape(ar, tile_sz, ac, tile_sz, c_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(ar * ac, tile_sz, tile_sz, c_dim)[:2]
        )
        u8 = renderer._linear_to_srgb_u8(tiles[:, :, :, :3]).detach().cpu().numpy()
        return u8[0].copy(), u8[1].copy()

    def _compute_ik_action(target_pad_xyz: tuple[float, float, float], grip_open: float) -> torch.Tensor:
        hand_w = robot.data.body_pos_w.torch[:, hand_body_idx, :] - env_origins
        fl_w = robot.data.body_pos_w.torch[:, left_finger_idx, :] - env_origins
        fr_w = robot.data.body_pos_w.torch[:, right_finger_idx, :] - env_origins
        pad_w = 0.5 * (fl_w + fr_w)
        pad_w[:, 2] -= 0.036
        pad_offset_w = pad_w - hand_w

        base_pos = robot.data.root_pos_w.torch - env_origins
        pad_tgt = torch.tensor(
            [[target_pad_xyz[0], target_pad_xyz[1], target_pad_xyz[2]]], device="cuda:0", dtype=torch.float32
        )
        tgt_hand_b = (pad_tgt - pad_offset_w) - base_pos
        pose_cmd = torch.cat([tgt_hand_b, down_quat_w], dim=-1)
        ik.set_command(pose_cmd)
        q_cur = robot.data.joint_pos.torch[:, arm_joint_ids]
        ee_pos_b = hand_w - base_pos
        ee_quat = robot.data.body_quat_w.torch[:, hand_body_idx, :]
        jac = robot.root_physx_view.get_jacobians() if hasattr(robot, "root_physx_view") else None
        jac_all = jac if jac is not None else robot.data.body_com_jacobian_w.torch
        ee_jac = jac_all[:, hand_body_idx - 1, :, arm_joint_ids]
        q_des = ik.compute(ee_pos_b, ee_quat, ee_jac, q_cur)
        q_des = q_cur + (q_des - q_cur).clamp(-0.22, 0.22)
        q_all = robot.data.joint_pos.torch.clone()
        q_all[:, arm_joint_ids] = q_des
        q_all[:, finger_joint_ids] = float(grip_open)
        return q_all

    n_frames = max(int(args.frames), 32)
    rx, ry = red_init_xy
    obj_lbl = "3DGS Bonsai" if args.dynamic_gs_object else "Crimson Cube"
    waypoints = [
        (0.00, (rx, ry, CUBE_REST_Z + 0.16), 0.04, f"Approach {obj_lbl}"),
        (0.26, (rx, ry, CUBE_REST_Z + 0.00), 0.04, "Lower to Grasp"),
        (0.42, (rx, ry, CUBE_REST_Z + 0.00), 0.00, "Close Gripper"),
        (0.74, (rx - 0.01, ry + 0.05, CUBE_REST_Z + 0.20), 0.00, f"Lift {obj_lbl} + Shadow Catcher" if args.dynamic_gs_object else f"Lift {obj_lbl}"),
        (1.00, (rx + 0.01, ry + 0.09, CUBE_REST_Z + 0.18), 0.00, "Hold Inside Full 3DGS Room"),
    ]

    def _sample_wp(u: float) -> tuple[tuple[float, float, float], float, str]:
        for i in range(len(waypoints) - 1):
            t0, p0, g0, lbl0 = waypoints[i]
            t1, p1, g1, lbl1 = waypoints[i + 1]
            if u <= t1 or i == len(waypoints) - 2:
                a = _smoothstep((u - t0) / max(t1 - t0, 1e-6))
                pos = (
                    p0[0] + (p1[0] - p0[0]) * a,
                    p0[1] + (p1[1] - p0[1]) * a,
                    p0[2] + (p1[2] - p0[2]) * a,
                )
                grip = g0 + (g1 - g0) * a
                return pos, grip, (lbl0 if a < 0.5 else lbl1)
        return waypoints[-1][1], waypoints[-1][2], waypoints[-1][3]

    # Pass 1: Pure steady-state 1280x720 WMMA-RR + full-room 3DGS render (zero resolution thrashing!)
    render_ms_samples: list[float] = []
    hero_frames_raw: list[np.ndarray] = []
    frame_meta: list[tuple[str, float, bool]] = []
    saved_states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    last_profile_json = ""
    max_cube_z = CUBE_REST_Z
    init_cube_z = float(red_cube.data.root_pos_w.torch[0, 2].item())

    for f_idx in range(n_frames):
        u = float(f_idx) / float(max(n_frames - 1, 1))
        tgt_pos, grip_open, phase_lbl = _sample_wp(u)
        q_cmd = _compute_ik_action(tgt_pos, grip_open)
        _set_joint_pos_target(q_cmd)
        for _ in range(4):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt=sim.cfg.dt)

        cube_z = float(red_cube.data.root_pos_w.torch[0, 2].item())
        max_cube_z = max(max_cube_z, cube_z)
        lifted = (cube_z - init_cube_z) > 0.08

        t_r0 = time.perf_counter()
        sim.render()
        cam.update(dt=sim.cfg.dt * 4)
        torch.cuda.synchronize()
        wall_render_ms = (time.perf_counter() - t_r0) * 1000.0
        eng_ms = float(renderer.last_render_stats.get("last_render_ms", 0.0) or 0.0)
        render_ms = eng_ms if eng_ms > 0.05 else wall_render_ms
        if f_idx >= 6:
            render_ms_samples.append(render_ms)

        rgb = cam.data.output["rgb"].torch[0].detach().cpu().numpy().copy()
        hero_frames_raw.append(rgb)
        frame_meta.append((phase_lbl, (cube_z - init_cube_z) * 100.0, lifted))
        saved_states.append((
            robot.data.joint_pos.torch.clone(),
            red_cube.data.root_link_pose_w.torch.clone(),
            scene["blue_cube"].data.root_link_pose_w.torch.clone(),
        ))

        if args.profile and f_idx == n_frames - 1 and hasattr(renderer._lib, "rpt_get_pass_timings_json"):
            buf = ctypes.create_string_buffer(4096)
            if renderer._lib.rpt_get_pass_timings_json(renderer._engine, buf, len(buf)):
                last_profile_json = buf.value.decode("utf-8", errors="replace")

    med_ms = statistics.median(render_ms_samples) if render_ms_samples else 0.0
    avg_ms = statistics.mean(render_ms_samples) if render_ms_samples else 0.0
    med_fps = 1000.0 / max(med_ms, 0.1)

    # Pass 2: Speckle-free batched multi-view Top + Wrist cameras (spp=4, 256x256) replaying exact poses
    snap_approach = int(n_frames * 0.14)
    snap_grasp = int(n_frames * 0.40)
    snap_lift = int(n_frames * 0.80)

    wrist_video_frames: list[np.ndarray] = []
    mv_top_lift: np.ndarray | None = None
    mv_wrist_lift: np.ndarray | None = None
    for f_idx, (q_s, red_p, blue_p) in enumerate(saved_states):
        robot.write_joint_state_to_sim_index(position=q_s, velocity=torch.zeros_like(q_s))
        red_cube.write_root_link_pose_to_sim_index(root_pose=red_p)
        scene["blue_cube"].write_root_link_pose_to_sim_index(root_pose=blue_p)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=sim.cfg.dt)
        renderer._sync_dynamic_transforms()
        # Use spp=4 for crisp, speckle-free Top+Wrist showcase snapshots and spp=2 for smooth video PiP
        spp_use = 4 if f_idx == snap_lift else 2
        mv_top, mv_wrist = _render_multiview_top_wrist(tile_sz=256 if f_idx == snap_lift else 192, spp=spp_use)
        wrist_video_frames.append(mv_wrist)
        if f_idx == snap_lift:
            mv_top_lift, mv_wrist_lift = mv_top, mv_wrist

    assert mv_top_lift is not None and mv_wrist_lift is not None
    mv_top_std = float(mv_top_lift.std())
    mv_wrist_std = float(mv_wrist_lift.std())
    mv_diff_l1 = float(np.abs(mv_top_lift.astype(np.float32) - mv_wrist_lift.astype(np.float32)).mean())
    assert mv_top_std > 8.0 and mv_wrist_std > 8.0 and mv_diff_l1 > 10.0, (
        f"Multi-view 3DGS failed sanity check: top_std={mv_top_std:.2f}, wrist_std={mv_wrist_std:.2f}, diff={mv_diff_l1:.2f}"
    )

    video_proc, encoder_label = open_video_writer(args.video_out, args.width, args.height, fps=30)
    print(f"[3dgs-sim] Encoding {n_frames} dual-view frames @ {args.width}x{args.height} -> {args.video_out} ({encoder_label})", flush=True)
    sheet_frames: dict[str, np.ndarray] = {}
    hero_frame: np.ndarray | None = None

    for f_idx, rgb in enumerate(hero_frames_raw):
        phase_lbl, delta_cm, lifted = frame_meta[f_idx]
        frame_with_pip = _composite_overlay(
            rgb,
            title=f"Real-to-Sim Full-Room 3DGS + Isaac Lab v3.1  |  Franka Panda ({phase_lbl})",
            subtitle=(
                f"RX 7800 XT  |  {renderer.gaussian_count:,} full-room {args.scene} splats + WMMA-RR 720p ({med_fps:.1f} FPS)"
                f"  |  Lift Δz={delta_cm:+.1f} cm"
            ),
            wrist_rgb=wrist_video_frames[f_idx],
            lifted=lifted,
        )
        assert video_proc.stdin is not None
        video_proc.stdin.write(frame_with_pip.tobytes())

        if f_idx in (snap_approach, snap_grasp, snap_lift):
            clean = _composite_overlay(
                rgb,
                title=f"Real-to-Sim Full-Room 3DGS + Isaac Lab v3.1  |  Franka Panda ({phase_lbl})",
                subtitle=(
                    f"RX 7800 XT  |  {renderer.gaussian_count:,} full-room {args.scene} splats + WMMA-RR 720p ({med_fps:.1f} FPS)"
                    f"  |  Lift Δz={delta_cm:+.1f} cm"
                ),
                wrist_rgb=None,
                lifted=lifted,
            )
            if f_idx == snap_approach:
                sheet_frames["approach"] = clean
            elif f_idx == snap_grasp:
                sheet_frames["grasp"] = clean
            elif f_idx == snap_lift:
                sheet_frames["lift"] = clean
                hero_frame = frame_with_pip.copy()

    if video_proc.stdin is not None:
        video_proc.stdin.close()
    rc = video_proc.wait(timeout=60)
    assert rc == 0, f"ffmpeg failed with exit code {rc}"

    from PIL import Image, ImageDraw

    mv_panel = np.full((360, 640, 3), 14, dtype=np.uint8)
    im_top = Image.fromarray(mv_top_lift).resize((276, 276), Image.Resampling.LANCZOS)
    im_wr = Image.fromarray(mv_wrist_lift).resize((276, 276), Image.Resampling.LANCZOS)
    im_p = Image.fromarray(mv_panel)
    im_p.paste(im_top, (28, 48))
    im_p.paste(im_wr, (336, 48))
    dr_p = ImageDraw.Draw(im_p)
    f_sub = _load_font(14)
    dr_p.text((48, 330), "Top Cam (rpt_render_batch, 4 SPP)", font=f_sub, fill=(220, 232, 248))
    dr_p.text((352, 330), "Wrist Cam (rpt_render_batch, 4 SPP)", font=f_sub, fill=(220, 232, 248))
    sheet_frames["multiview"] = np.asarray(im_p, dtype=np.uint8)

    assert hero_frame is not None
    args.hero_out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(hero_frame).save(args.hero_out)
    _save_contact_sheet(
        [
            (f"1. Approach {obj_lbl}", sheet_frames["approach"]),
            ("2. Grasp (Newton MJWarp)", sheet_frames["grasp"]),
            (f"3. Lift {obj_lbl} + Shadow Catcher" if args.dynamic_gs_object else "3. Lift Inside Full 3DGS Room", sheet_frames["lift"]),
            ("4. Batched Multi-View Top + Wrist", sheet_frames["multiview"]),
        ],
        args.sheet_out,
    )

    # Report exact dynamic 3DGS group binding & world bbox at step 0 vs peak lift
    g_bind = getattr(renderer, "_gs_object_bindings", [])
    g_xf = getattr(renderer, "_gs_group_xforms", None)
    if g_bind and g_xf is not None and len(g_xf) > 1:
        peak_pos = np.asarray(g_xf[1, :3], dtype=np.float32)
        obj_min = np.array([-0.0642, -0.0771, -0.0449 + 0.025], dtype=np.float32)
        obj_max = np.array([0.0732, 0.0591, 0.0508 + 0.025], dtype=np.float32)
        step0_pos = np.array([red_init_xy[0], red_init_xy[1], init_cube_z], dtype=np.float32)
        print(
            f"DYNAMIC_GS_BINDING={g_bind} "
            f"step0_bbox=({(step0_pos + obj_min).round(3).tolist()}..{(step0_pos + obj_max).round(3).tolist()}) "
            f"end_bbox=({(peak_pos + obj_min).round(3).tolist()}..{(peak_pos + obj_max).round(3).tolist()})",
            flush=True,
        )

    lift_delta_m = max_cube_z - init_cube_z
    print(
        "REAL2SIM_METRICS="
        + json.dumps(
            {
                "scene": args.scene,
                "splats": int(renderer.gaussian_count),
                "width": int(args.width),
                "height": int(args.height),
                "frames": int(n_frames),
                "render_median_ms": round(med_ms, 3),
                "render_mean_ms": round(avg_ms, 3),
                "render_fps": round(med_fps, 2),
                "lift_delta_m": round(lift_delta_m, 4),
                "mv_top_std": round(mv_top_std, 2),
                "mv_wrist_std": round(mv_wrist_std, 2),
                "mv_diff_l1": round(mv_diff_l1, 2),
                "video_encoder": encoder_label,
                "video_bytes": int(args.video_out.stat().st_size),
                "hero_png": str(args.hero_out),
                "sheet_png": str(args.sheet_out),
                "video_mp4": str(args.video_out),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if last_profile_json:
        print("GPU_PROFILE=" + last_profile_json, flush=True)

    renderer.close()
    sim.clear_instance()
    assert lift_delta_m > 0.06, f"Expected Franka cube lift > 6 cm, got {lift_delta_m * 100:.1f} cm"
    print("ISAACLAB_3DGS_REAL2SIM_VERIFY=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
