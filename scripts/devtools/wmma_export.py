#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Verified FP16 cooperative-matrix (WMMA) C++ weight-header generator.

Used across neural denoiser, WMMA Ray Reconstruction, and Online NRC pipelines so
every weight table written into `plugins/hdRadeonPathTracer/*.hpp` is quantized to
exact IEEE-754 float16, range-checked against FP16 overflow, and emitted cleanly.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np


def export_wmma_weights_header(
    weights_flat: Iterable[float] | np.ndarray,
    out_path: Path,
    *,
    array_name: str,
    description: str,
    namespace: str = "radeon_pt",
    max_abs: float = 64.0,
    count_name: str | None = None,
    func_name: str | None = None,
) -> dict[str, float | int | str]:
    """Quantize `weights_flat` to FP16 and emit a deterministic C++ header."""
    arr_f32 = np.asarray(list(weights_flat) if not isinstance(weights_flat, np.ndarray) else weights_flat, dtype=np.float32).ravel()
    if arr_f32.size == 0:
        raise ValueError("weights_flat must be non-empty")
    if not bool(np.isfinite(arr_f32).all()):
        raise ValueError("weights_flat contains NaN or Inf")
    peak = float(np.abs(arr_f32).max())
    if peak >= max_abs:
        raise ValueError(f"Weight magnitude {peak:.4f} exceeds safe FP16 ceiling {max_abs}")

    arr_f16 = arr_f32.astype(np.float16).astype(np.float32)
    n = int(arr_f16.size)
    lines = [
        "// Copyright 2026 isaac-radeon-bridge contributors",
        "// SPDX-License-Identifier: Apache-2.0",
        "//",
        f"// {description}",
        f"// Exact count: {n} IEEE-754 FP16-quantized weights ({n * 2} bytes on GPU).",
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstddef>",
        "",
        f"namespace {namespace} {{",
        "",
    ]
    if count_name:
        lines.append(f"inline constexpr std::size_t {count_name} = {n};")
        lines.append("")
    lines.append(f"inline constexpr std::array<float, {n}> {array_name} = {{")
    row: list[str] = []
    for v in arr_f16:
        fv = 0.0 if abs(float(v)) < 1e-8 else float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite FP16 value: {fv}")
        row.append(f"{fv:+.6f}f")
        if len(row) == 8:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.append("};")
    if func_name:
        lines.extend([
            "",
            f"inline const std::array<float, {n}>& {func_name}() {{",
            f"    return {array_name};",
            "}",
        ])
    lines.extend([
        "",
        f"}} // namespace {namespace}",
        "",
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "path": str(out_path),
        "array_name": array_name,
        "count": n,
        "bytes_fp16": n * 2,
        "max_abs": round(float(np.abs(arr_f16).max()), 6),
    }
