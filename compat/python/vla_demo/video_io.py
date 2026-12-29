# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Video encoding (AMD Radeon VA-API VCN hardware H.264 with libx264 fallback) and frame overlay."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np


def detect_vaapi_render_node() -> str | None:
    """Select the best AMD Radeon `/dev/dri/renderD*` node (preferring discrete GPU by VRAM)."""
    explicit = os.environ.get("ISAAC_RADEON_VAAPI_DEVICE", "").strip()
    if explicit:
        return explicit if Path(explicit).exists() else None

    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return None

    candidates: list[tuple[int, int, str]] = []
    for entry in sorted(drm_root.glob("renderD*")):
        dev_node = f"/dev/dri/{entry.name}"
        if not os.access(dev_node, os.R_OK | os.W_OK):
            continue
        dev_dir = entry / "device"
        vendor = ""
        try:
            vendor = (dev_dir / "vendor").read_text(encoding="utf-8").strip().lower()
        except OSError:
            pass
        is_amd = 1 if vendor == "0x1002" else 0
        vram_mb = 0
        try:
            vram_mb = int((dev_dir / "mem_info_vram_total").read_text(encoding="utf-8").strip()) // (1024 * 1024)
        except (OSError, ValueError):
            pass
        candidates.append((is_amd, vram_mb, dev_node))

    if not candidates:
        return None
    candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return candidates[0][2]


@lru_cache(maxsize=4)
def probe_h264_vaapi(render_node: str) -> bool:
    """Verify `ffmpeg` can actually open and encode with `h264_vaapi` on `render_node`."""
    if not render_node or shutil.which("ffmpeg") is None or not Path(render_node).exists():
        return False
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=black:s=128x128:r=30:d=0.07",
        "-vaapi_device", render_node,
        "-vf", "format=nv12,hwupload",
        "-c:v", "h264_vaapi", "-qp", "24",
        "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=5, check=False)
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def build_ffmpeg_video_cmd(
    out_path: Path,
    width: int,
    height: int,
    *,
    fps: int = 30,
    encoder: str | None = None,
) -> tuple[list[str], str]:
    """Build an ffmpeg raw-RGB24 stdin encoding command using `h264_vaapi` when available."""
    choice = (encoder or os.environ.get("ISAAC_RADEON_VIDEO_ENCODER", "auto")).strip().lower()
    if choice not in ("auto", "vaapi", "libx264"):
        choice = "auto"

    base_in = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{int(width)}x{int(height)}", "-pix_fmt", "rgb24", "-r", str(int(fps)), "-i", "-",
    ]

    if choice in ("auto", "vaapi"):
        node = detect_vaapi_render_node()
        if node is not None and probe_h264_vaapi(node):
            cmd = [
                *base_in,
                "-vaapi_device", node,
                "-vf", "format=nv12,hwupload",
                "-c:v", "h264_vaapi", "-qp", "20",
                "-movflags", "+faststart", str(out_path),
            ]
            return cmd, f"h264_vaapi ({node})"

    cmd = [
        *base_in,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_path),
    ]
    return cmd, "libx264"


def open_video_writer(
    out_path: Path,
    width: int,
    height: int,
    *,
    fps: int = 30,
    encoder: str | None = None,
) -> tuple[subprocess.Popen[bytes], str]:
    """Spawn an ffmpeg stdin raw-RGB24 video encoder (AMD VA-API HW H.264 with safe libx264 fallback)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd, label = build_ffmpeg_video_cmd(out_path, width, height, fps=fps, encoder=encoder)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return proc, label


def _load_font(candidates: tuple[str, ...], size: int):
    from PIL import ImageFont

    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _annotate_eval_frame(
    hero_rgb: np.ndarray,
    policy_rgb: np.ndarray,
    *,
    rollout_idx: int,
    rollout_total: int,
    status_text: str,
    lifted: bool,
    infer_ms: float,
    wrist_rgb: np.ndarray | None = None,
    policy_label: str = "LeRobot ACT Policy (RGB-Only Closed-Loop)",
) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.fromarray(hero_rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    mono_fonts = (
        "/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Medium.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    )
    bold_fonts = (
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    f_pip = _load_font(mono_fonts, 14)

    if wrist_rgb is not None:
        pip_sz = 192
        px = img.width - pip_sz - 24
        py1 = 20
        pip_top = Image.fromarray(policy_rgb).resize((pip_sz, pip_sz), Image.Resampling.BILINEAR)
        draw.rectangle([px - 3, py1 - 3, px + pip_sz + 3, py1 + pip_sz + 28], fill=(10, 14, 22, 215))
        img.paste(pip_top, (px, py1))
        draw.text((px + 8, py1 + pip_sz + 6), "Top Cam (128x128)", font=f_pip, fill=(210, 224, 245, 255))

        py2 = py1 + pip_sz + 40
        pip_w = Image.fromarray(wrist_rgb).resize((pip_sz, pip_sz), Image.Resampling.BILINEAR)
        draw.rectangle([px - 3, py2 - 3, px + pip_sz + 3, py2 + pip_sz + 28], fill=(10, 14, 22, 215))
        img.paste(pip_w, (px, py2))
        draw.text((px + 8, py2 + pip_sz + 6), "Wrist Cam (128x128)", font=f_pip, fill=(210, 224, 245, 255))
    else:
        pip = Image.fromarray(policy_rgb).resize((240, 240), Image.Resampling.BILINEAR)
        px = img.width - pip.width - 24
        py = 24
        draw.rectangle([px - 3, py - 3, px + pip.width + 3, py + pip.height + 32], fill=(10, 14, 22, 215))
        img.paste(pip, (px, py))
        draw.text((px + 8, py + pip.height + 7), "Policy Input (128x128 RGB)", font=f_pip, fill=(210, 224, 245, 255))

    f_t = _load_font(bold_fonts, 20)
    f_s = _load_font(mono_fonts, 14)
    title = f"Isaac Lab v3.1 + {policy_label}  |  Rollout {rollout_idx}/{rollout_total} (1.0x Realtime)"
    sub = f"AMD Radeon RX 7800 XT  |  ROCm PyTorch ({infer_ms:.2f} ms) + Vulkan Path Tracer  |  {status_text}"
    bar_h = 68
    y0 = img.height - bar_h
    draw.rectangle([0, y0, img.width, img.height], fill=(8, 11, 18, 200))
    draw.rectangle([0, y0, img.width, y0 + 2], fill=(34, 197, 94, 240) if lifted else (237, 28, 36, 240))
    draw.text((24, y0 + 11), title, font=f_t, fill=(246, 249, 255, 255))
    draw.text((24, y0 + 40), sub, font=f_s, fill=(182, 198, 222, 255))
    return np.asarray(img, dtype=np.uint8)
