# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Centralized typed environment configuration and opt-in JSONL decision trace.

Provides one canonical authority for parsing `ISAAC_RADEON_*` runtime overrides
(with finite-float clamping, explicit invalid-value reporting, and per-component
kill switches) plus a zero-overhead opt-in chronological decision trace
(`ISAAC_RADEON_TRACE_LOG=/path/to/trace.jsonl`) so multi-layer compatibility
decisions (ENV, GPU_SELECT, ROCM_TORCH, PT_CAPI, HIP_INTEROP, SENSORS) are
machine-inspectable without altering default runtime overhead.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Any, Collection, Mapping

_TRACE_LOCK = threading.Lock()


def resolve_trace_log_path(env: Mapping[str, str] | None = None) -> str:
    """Resolve unified trace log path (`ISAAC_RADEON_TRACE_LOG` or legacy `ISAAC_RADEON_COMPAT_TRACE`)."""
    src = os.environ if env is None else env
    primary = src.get("ISAAC_RADEON_TRACE_LOG", "").strip()
    if primary:
        return primary
    return src.get("ISAAC_RADEON_COMPAT_TRACE", "").strip()


def trace_event(layer: str, action: str, **fields: Any) -> None:
    """Append one structured JSONL event when `ISAAC_RADEON_TRACE_LOG` (or `ISAAC_RADEON_COMPAT_TRACE`) is set."""
    log_path = resolve_trace_log_path()
    if not log_path:
        return
    record: dict[str, Any] = {
        "ts": round(time.time(), 6),
        "pid": os.getpid(),
        "layer": str(layer),
        "action": str(action),
    }
    for k, v in fields.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            record[k] = v
        else:
            record[k] = str(v)
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    try:
        with _TRACE_LOCK:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
    except OSError:
        pass


def parse_env_bool(
    name: str,
    default: bool,
    *,
    env: Mapping[str, str] | None = None,
    trace_layer: str = "ENV",
) -> bool:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or raw.strip() == "":
        return bool(default)
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        val = True
    elif norm in ("0", "false", "no", "off"):
        val = False
    else:
        trace_event(trace_layer, "env_invalid_bool", name=name, raw=raw, fallback=bool(default))
        return bool(default)
    trace_event(trace_layer, "env_bool", name=name, raw=raw, effective=val)
    return val


def parse_env_int(
    name: str,
    default: int | None,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    env: Mapping[str, str] | None = None,
    trace_layer: str = "ENV",
) -> int | None:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        trace_event(trace_layer, "env_invalid_int", name=name, raw=raw, fallback=default)
        return default
    clamped = parsed
    if min_value is not None and clamped < min_value:
        clamped = min_value
    if max_value is not None and clamped > max_value:
        clamped = max_value
    if clamped != parsed:
        trace_event(trace_layer, "env_clamped_int", name=name, raw=raw, parsed=parsed, effective=clamped)
    else:
        trace_event(trace_layer, "env_int", name=name, effective=clamped)
    return clamped


def parse_env_float(
    name: str,
    default: float | None,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    env: Mapping[str, str] | None = None,
    trace_layer: str = "ENV",
) -> float | None:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        trace_event(trace_layer, "env_invalid_float", name=name, raw=raw, fallback=default)
        return default
    if not math.isfinite(parsed):
        trace_event(trace_layer, "env_nonfinite_float", name=name, raw=raw, fallback=default)
        return default
    clamped = parsed
    if min_value is not None and clamped < min_value:
        clamped = float(min_value)
    if max_value is not None and clamped > max_value:
        clamped = float(max_value)
    if clamped != parsed:
        trace_event(trace_layer, "env_clamped_float", name=name, raw=raw, parsed=parsed, effective=clamped)
    else:
        trace_event(trace_layer, "env_float", name=name, effective=clamped)
    return clamped


def parse_env_choice(
    name: str,
    default: str,
    choices: Collection[str],
    *,
    env: Mapping[str, str] | None = None,
    trace_layer: str = "ENV",
) -> str:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or raw.strip() == "":
        return default
    norm = raw.strip().lower()
    if norm not in choices:
        trace_event(trace_layer, "env_invalid_choice", name=name, raw=raw, fallback=default)
        return default
    trace_event(trace_layer, "env_choice", name=name, effective=norm)
    return norm


def load_pathtracer_env_overrides(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Parse canonical `ISAAC_RADEON_PT_*` env overrides into `RadeonPathTracerRendererCfg` kwargs."""
    src = os.environ if env is None else env
    kwargs: dict[str, Any] = {}
    spp = parse_env_int("ISAAC_RADEON_PT_SPP", None, min_value=1, max_value=64, env=src, trace_layer="PT_ENV")
    if spp is not None:
        kwargs["samples_per_frame"] = spp
    bounces = parse_env_int("ISAAC_RADEON_PT_BOUNCES", None, min_value=1, max_value=10, env=src, trace_layer="PT_ENV")
    if bounces is not None:
        kwargs["max_bounces"] = bounces
    if "ISAAC_RADEON_PT_DENOISE" in src and src["ISAAC_RADEON_PT_DENOISE"].strip() != "":
        kwargs["enable_denoise"] = parse_env_bool("ISAAC_RADEON_PT_DENOISE", True, env=src, trace_layer="PT_ENV")
    scale = parse_env_float(
        "ISAAC_RADEON_PT_RENDER_SCALE", None, min_value=0.5, max_value=1.0, env=src, trace_layer="PT_ENV"
    )
    if scale is not None:
        kwargs["render_scale"] = scale
    if "ISAAC_RADEON_PT_RL_FAST" in src and src["ISAAC_RADEON_PT_RL_FAST"].strip() != "":
        kwargs["rl_fast"] = parse_env_bool("ISAAC_RADEON_PT_RL_FAST", False, env=src, trace_layer="PT_ENV")
    return kwargs


ENV_CATALOG: dict[str, dict[str, Any]] = {
    "ISAAC_RADEON_TRACE_LOG": {"type": "path", "default": "", "layer": "ALL", "desc": "Unified opt-in chronological JSONL trace across C, C++, and Python."},
    "ISAAC_RADEON_COMPAT_TRACE": {"type": "path", "default": "", "layer": "SHIM", "desc": "Legacy alias for ISAAC_RADEON_TRACE_LOG."},
    "ISAAC_RADEON_VK_DEVICE": {"type": "str", "default": "auto", "layer": "GPU_SELECT", "desc": "Explicit Vulkan vendor:device override for MESA_VK_DEVICE_SELECT."},
    "ISAAC_RADEON_PT_RENDER_SCALE": {"type": "float", "default": 1.0, "min": 0.5, "max": 1.0, "layer": "PT_ENV", "desc": "Internal ray-trace resolution scale (0.50-1.00)."},
    "ISAAC_RADEON_PT_SPP": {"type": "int", "default": 2, "min": 1, "max": 64, "layer": "PT_ENV", "desc": "Kitless PathTracer samples per frame."},
    "ISAAC_RADEON_PT_SPP_PER_FRAME": {"type": "int", "default": 2, "min": 1, "max": 64, "layer": "PT_HYDRA", "desc": "Hydra PathTracer samples per frame."},
    "ISAAC_RADEON_PT_BOUNCES": {"type": "int", "default": 4, "min": 1, "max": 10, "layer": "PT_ENV", "desc": "Kitless PathTracer max path bounces."},
    "ISAAC_RADEON_PT_MAX_BOUNCES": {"type": "int", "default": 4, "min": 1, "max": 10, "layer": "PT_HYDRA", "desc": "Hydra PathTracer max path bounces."},
    "ISAAC_RADEON_PT_DENOISE": {"type": "bool", "default": True, "layer": "PT_ENV", "desc": "Enable AI/spatial denoising."},
    "ISAAC_RADEON_PT_DENOISER": {"type": "choice", "default": "auto", "choices": ("auto", "atrous", "atrous-fast", "neural", "neural-wmma", "neural-alu", "rr", "wmma-rr", "alu-rr", "oidn", "oidn-always", "off"), "layer": "PT_VK", "desc": "PathTracer denoiser mode (including 3-pass 3x3 atrous-fast, Vulkan WMMA neural denoiser, 1x G-Buffer + 0.5x Ray Reconstruction rr/wmma-rr/alu-rr, & RDNA2 ALU fallback)."},
    "ISAAC_RADEON_PT_RL_FAST": {"type": "bool", "default": False, "layer": "PT_VK", "desc": "High-FPS RL/VLA vision preset (atrous-fast 3-pass 3x3 SVGF, 2-bounce SHaRC cache, skips ReSTIR-GI spatial / ReSTIR-Spec / default bloom unless explicitly overridden)."},
    "ISAAC_RADEON_PT_QUALITY": {"type": "choice", "default": "balanced", "choices": ("realtime", "60fps", "upscale", "interactive", "fast", "low", "balanced", "default", "medium", "high", "quality", "production", "cinematic", "ultra", "reference"), "layer": "PT_HYDRA", "desc": "Hydra PathTracer quality preset."},
    "ISAAC_RADEON_PT_UP_AXIS": {"type": "choice", "default": "auto", "choices": ("y", "z", "auto"), "layer": "PT_HYDRA", "desc": "Hydra PathTracer stage up-axis override."},
    "ISAAC_RADEON_PT_TEMPORAL": {"type": "bool", "default": True, "layer": "PT_VK", "desc": "Enable temporal reprojection."},
    "ISAAC_RADEON_PT_RESTIR": {"type": "bool", "default": True, "layer": "PT_VK", "desc": "Enable ReSTIR-DI direct light resampling."},
    "ISAAC_RADEON_PT_RESTIR_GI": {"type": "bool", "default": True, "layer": "PT_VK", "desc": "Enable ReSTIR-GI indirect light resampling."},
    "ISAAC_RADEON_PT_RESTIR_GI_SPATIAL": {"type": "bool", "default": True, "layer": "PT_VK", "desc": "Enable ReSTIR-GI spatial reuse pass."},
    "ISAAC_RADEON_PT_RESTIR_SPEC": {"type": "bool", "default": True, "layer": "PT_VK", "desc": "Enable Specular ReSTIR glossy reflection spatial reuse (Pass 1.6)."},
    "ISAAC_RADEON_PT_RADIANCE_CACHE": {"type": "choice", "default": "auto", "choices": ("auto", "on", "off", "1", "0", "true", "false"), "layer": "PT_VK", "desc": "Enable World-Space Spatiotemporal Radiance Hash-Grid Cache (NRC-equivalent infinite-bounce GI)."},
    "ISAAC_RADEON_PT_WAVEFRONT": {"type": "choice", "default": "0", "choices": ("0", "1", "auto", "off", "on", "true", "false"), "layer": "PT_VK", "desc": "Enable Wavefront Path Tracing with 16-bucket Material/Direction sorting (AMD SER equivalent)."},
    "ISAAC_RADEON_PT_UPSCALER": {"type": "choice", "default": "taau", "choices": ("taau", "spatial"), "layer": "PT_VK", "desc": "Upscaler mode when renderScale < 1.0 (motion-vector TAAU vs spatial Catmull-Rom + RCAS)."},
    "ISAAC_RADEON_PT_BLOOM": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "layer": "PT_VK", "desc": "Physical HDR bloom intensity (0.0 disables bloom)."},
    "ISAAC_RADEON_PT_BLOOM_THRESHOLD": {"type": "float", "default": 2.5, "min": 0.1, "max": 32.0, "layer": "PT_VK", "desc": "Linear HDR luminance threshold for physical bloom extraction."},
    "ISAAC_RADEON_PT_AUTO_EXPOSURE": {"type": "bool", "default": False, "layer": "PT_VK", "desc": "Enable 64-bin log-luminance histogram eye-adaptation auto-exposure."},
    "ISAAC_RADEON_PT_MOTION_BLUR": {"type": "float", "default": 0.0, "min": 0.0, "max": 2.0, "layer": "PT_VK", "desc": "Shutter-scaled velocity motion blur strength (0.0 disables)."},
    "ISAAC_RADEON_PT_FXAA": {"type": "bool", "default": True, "layer": "PT_VK", "desc": "Enable FXAA / RCAS post-processing."},
    "ISAAC_RADEON_PT_MAX_SAMPLES": {"type": "int", "default": 128, "min": 1, "max": 4096, "layer": "PT_HYDRA", "desc": "Hydra PathTracer target max accumulated samples."},
    "ISAAC_RADEON_PT_LOG_STATS": {"type": "bool", "default": False, "layer": "PT_HYDRA", "desc": "Log Hydra PathTracer per-frame render stats."},
    "ISAAC_RADEON_PT_ZEROCOPY": {"type": "bool", "default": True, "layer": "PT_HYDRA", "desc": "Enable Vulkan-to-OpenGL zero-copy viewport interop."},
    "ISAAC_RADEON_PT_BLAS_COMPACTION": {"type": "bool", "default": True, "layer": "PT_VK", "desc": "Enable Vulkan BLAS compaction."},
    "ISAAC_RADEON_OIDN_BACKEND": {"type": "choice", "default": "cpu", "choices": ("cpu", "auto", "hip", "hip-unsafe"), "layer": "OIDN", "desc": "OIDN backend selection (CPU default avoids RDNA3 WMMA bug)."},
    "ISAAC_RADEON_OIDN_QUALITY": {"type": "choice", "default": "balanced", "choices": ("fast", "balanced", "high"), "layer": "OIDN", "desc": "OIDN filter quality override."},
    "ISAAC_RADEON_RENDERER": {"type": "choice", "default": "newton", "choices": ("newton", "pathtracer", "radeon_pathtracer", "vk_pathtracer"), "layer": "ISAACLAB", "desc": "Isaac Lab kitless camera renderer selection."},
    "ISAAC_RADEON_CAMERA_FALLBACK": {"type": "bool", "default": True, "layer": "ISAACLAB", "desc": "Kill switch for Isaac Lab camera renderer fallback."},
    "ISAAC_RADEON_MJWARP_GRAPH_CONDITIONAL": {"type": "bool", "default": False, "layer": "ISAACLAB", "desc": "Toggle CUDA 12.4 conditional graph workaround for MuJoCo Warp."},
    "ISAAC_RADEON_DISABLE_ROCM_TORCH": {"type": "bool", "default": False, "layer": "ROCM_TORCH", "desc": "Kill switch disabling native ROCm PyTorch sitecustomize redirect."},
    "ISAAC_RADEON_ROCM_TORCH_DIR": {"type": "path", "default": "", "layer": "ROCM_TORCH", "desc": "Path to native ROCm PyTorch overlay directory."},
    "ISAAC_RADEON_SINGLE_GPU_DEFAULT": {"type": "bool", "default": False, "layer": "SINGLE_GPU", "desc": "Default SimulationApp multi_gpu=False unless ISAAC_RADEON_ALLOW_MULTI_GPU=1."},
    "ISAAC_RADEON_ALLOW_MULTI_GPU": {"type": "bool", "default": False, "layer": "SINGLE_GPU", "desc": "Opt in to multi-GPU when ISAAC_RADEON_SINGLE_GPU_DEFAULT=1."},
    "ISAAC_RADEON_SENSOR_COMPAT": {"type": "bool", "default": False, "layer": "SENSORS", "desc": "Enable RadeonCamera / RadeonLidar compatibility aliases."},
    "ISAAC_RADEON_REPLICATOR_COMPAT": {"type": "bool", "default": False, "layer": "SENSORS", "desc": "Enable Radeon Replicator compatibility aliases."},
    "ISAAC_RADEON_SENSOR_PATHTRACER": {"type": "bool", "default": True, "layer": "SENSORS", "desc": "Use Vulkan HdRadeonPathTracer C-ABI engine for experimental RTX camera & Replicator RGB/AOVs."},
    "ISAAC_RADEON_SENSOR_SPP": {"type": "int", "default": 8, "min": 1, "max": 256, "layer": "SENSORS", "desc": "Samples per pixel for RadeonCameraSensor / Replicator PathTracer renders."},
    "ISAAC_RADEON_FORCE_CPU_RAYCAST": {"type": "bool", "default": False, "layer": "SENSORS", "desc": "Force CPU raycast fallback instead of P17 Vulkan ray-query backend."},
    "ISAAC_RADEON_OG_PATHTRACER_RGB": {"type": "bool", "default": False, "layer": "ROS2_ROUTER", "desc": "Use Vulkan PathTracer for ROS2CameraHelper RGB/normals instead of fast P17 shading."},
    "ISAAC_RADEON_NEWTON_SANITIZE_COLLIDERS": {"type": "bool", "default": True, "layer": "NEWTON", "desc": "Auto-sanitize zero-extent non-plane colliders in USD Session Layer for Newton Play."},
    "ISAAC_RADEON_DISABLE_GLINTEROP_SEMAPHORE_FIX": {"type": "bool", "default": False, "layer": "STORM_SHIM", "desc": "Kill switch for OpenGL semaphore interop guard in pxr-storm-shadow-shim."},
    "ISAAC_RADEON_VIDEO_ENCODER": {"type": "choice", "default": "auto", "choices": ("auto", "vaapi", "libx264"), "layer": "VLA_DEMO", "desc": "Video encoder for demo rollouts (`auto` uses AMD Radeon VA-API VCN H.264 with safe libx264 fallback)."},
    "ISAAC_RADEON_VAAPI_DEVICE": {"type": "path", "default": "", "layer": "VLA_DEMO", "desc": "Optional explicit `/dev/dri/renderD*` node override for VA-API hardware video encoding."},
}


__all__ = [
    "ENV_CATALOG",
    "load_pathtracer_env_overrides",
    "parse_env_bool",
    "parse_env_choice",
    "parse_env_float",
    "parse_env_int",
    "resolve_trace_log_path",
    "trace_event",
]
