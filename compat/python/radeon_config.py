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


def trace_event(layer: str, action: str, **fields: Any) -> None:
    """Append one structured JSONL event when `ISAAC_RADEON_TRACE_LOG` is set."""
    log_path = os.environ.get("ISAAC_RADEON_TRACE_LOG", "").strip()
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
    return kwargs


__all__ = [
    "load_pathtracer_env_overrides",
    "parse_env_bool",
    "parse_env_choice",
    "parse_env_float",
    "parse_env_int",
    "trace_event",
]
