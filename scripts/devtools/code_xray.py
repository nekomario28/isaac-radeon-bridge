#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-language codebase & contract x-ray for rapid investigation and refactoring.

Zero-dependency stdlib analyzer tailored to `isaac-radeon-bridge`:
  - `shaders`: inspects GLSL compute shaders (`local_size`, `binding = N`, `push_constant`
    std430 byte sizes, `shared` LDS budget) and verifies push-constant byte parity against
    C++ `static_assert(sizeof(*PushConstants) == ...)` in `plugins/hdRadeonPathTracer/pt_types.hpp`.
  - `env`: inventories all `HD_RADEON_*` and `ISAAC_RADEON_*` env vars across C++, GLSL,
    Python, and shell, showing read sites and flagging undocumented vars.
  - `symbols`: fast line-range symbol index across Python (AST), C/C++, and GLSL so large
    files (`radeon-pathtracer.comp`, `hydra_mdl_materialx.cpp`, `isaaclab_radeon_renderer.py`)
    can be sliced accurately in one command.
  - `isaaclab-api`: audits `compat/` and `scripts/` for Isaac Lab v3.0/v3.1/v3.2 deprecated
    or removed APIs and classifies compat-guarded vs unguarded sites.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

GLSL_TYPE_SIZE_ALIGN: dict[str, tuple[int, int]] = {
    "bool": (4, 4),
    "int": (4, 4),
    "uint": (4, 4),
    "float": (4, 4),
    "double": (8, 8),
    "float16_t": (2, 2),
    "uint16_t": (2, 2),
    "int16_t": (2, 2),
    "vec2": (8, 8),
    "ivec2": (8, 8),
    "uvec2": (8, 8),
    "f16vec2": (4, 4),
    "vec3": (12, 16),
    "ivec3": (12, 16),
    "uvec3": (12, 16),
    "vec4": (16, 16),
    "ivec4": (16, 16),
    "uvec4": (16, 16),
    "f16vec4": (8, 8),
    "mat3": (48, 16),
    "mat4": (64, 16),
}

# Mapping from shader filename stem -> C++ PushConstants struct name in pt_types.hpp
SHADER_TO_CPP_PUSH: dict[str, str] = {
    "radeon-pathtracer-denoise": "DenoisePushConstants",
    "radeon-pathtracer-aa": "FxaaPushConstants",
    "radeon-pathtracer-restir-gi": "RestirGiPushConstants",
    "radeon-pathtracer-rc-resolve": "RcResolvePushConstants",
    "radeon-pathtracer-post": "PostPushConstants",
    "radeon-pathtracer-taau": "TaauPushConstants",
    "radeon-pathtracer-restir-spec": "RestirSpecPushConstants",
    "radeon-pathtracer-neural-wmma": "NeuralDenoisePushConstants",
    "radeon-pathtracer-neural-alu": "NeuralDenoisePushConstants",
    "radeon-pathtracer-gbuf-primary": "RrGbufPushConstants",
    "radeon-pathtracer-wmma-rr": "RrDenoisePushConstants",
    "radeon-pathtracer-alu-rr": "RrDenoisePushConstants",
    "radeon-pathtracer-wf-raygen": "WfPushConstants",
    "radeon-pathtracer-wf-intersect": "WfPushConstants",
    "radeon-pathtracer-wf-sort": "WfPushConstants",
    "radeon-pathtracer-wf-shade": "WfPushConstants",
    "radeon-pathtracer-gs-project": "GsProjectPushConstants",
    "radeon-pathtracer-gs-prefix": "GsPrefixPushConstants",
    "radeon-pathtracer-gs-bin": "GsBinPushConstants",
    "radeon-pathtracer-gs-raster": "GsRasterPushConstants",
}

ISAACLAB_DEPRECATION_PATTERNS: list[tuple[str, str, str]] = [
    ("isaaclab_physx", "removed_in_v3.1+", r"\bisaaclab_physx\b"),
    ("isaacsim_rtx", "removed_in_v3.2", r"\bisaacsim_rtx\b"),
    ("isaacsim_physx", "removed_in_v3.2", r"\bisaacsim_physx\b"),
    ("set_joint_position_target", "deprecated_v3.1", r"\.set_joint_position_target\s*\("),
    ("write_root_state_to_sim", "deprecated_v3.0+", r"\.write_root_state_to_sim\s*\("),
    ("write_joint_state_to_sim", "deprecated_v3.1", r"\.write_joint_state_to_sim\s*\("),
    ("write_root_link_pose_to_sim", "deprecated_v3.1", r"\.write_root_link_pose_to_sim\s*\("),
    ("write_root_com_velocity_to_sim", "deprecated_v3.1", r"\.write_root_com_velocity_to_sim\s*\("),
    ("default_root_state", "deprecated_v3.0+", r"\.default_root_state\b"),
    ("newton_optix", "v3.1+_nvidia_only", r"\bnewton_optix\b"),
]


def _strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _align_up(offset: int, align: int) -> int:
    return (offset + align - 1) // align * align


def _parse_glsl_block_std430_size(body: str) -> tuple[int, list[dict[str, Any]]]:
    fields: list[dict[str, Any]] = []
    offset = 0
    max_align = 4
    cleaned = _strip_c_comments(body)
    for raw_stmt in cleaned.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        m = re.match(r"^(?:flat\s+)?(\w+)\s+(\w+)(?:\s*\[\s*(\d+)\s*\])?$", stmt)
        if not m:
            continue
        tname, fname, arr_n = m.group(1), m.group(2), m.group(3)
        size, align = GLSL_TYPE_SIZE_ALIGN.get(tname, (4, 4))
        count = int(arr_n) if arr_n else 1
        elem_stride = _align_up(size, align)
        offset = _align_up(offset, align)
        total_size = elem_stride * count
        fields.append(
            {
                "name": fname,
                "type": f"{tname}[{count}]" if arr_n else tname,
                "offset": offset,
                "size": total_size,
            }
        )
        offset += total_size
        max_align = max(max_align, align)
    return _align_up(offset, min(max_align, 16)) if fields else 0, fields


def parse_cpp_struct_sizes(pt_types_path: Path) -> dict[str, int]:
    if not pt_types_path.is_file():
        return {}
    text = pt_types_path.read_text(encoding="utf-8", errors="replace")
    out: dict[str, int] = {}
    for m in re.finditer(r"static_assert\s*\(\s*sizeof\s*\(\s*(\w+)\s*\)\s*==\s*(\d+)\s*\)", text):
        out[m.group(1)] = int(m.group(2))
    # Fallback: parse push constant structs lacking static_assert
    for m in re.finditer(r"struct\s+(?:alignas\(\d+\)\s+)?(\w+PushConstants)\s*\{([^}]*)\}", text, flags=re.S):
        sname, body = m.group(1), m.group(2)
        if sname in out:
            continue
        cleaned = _strip_c_comments(body)
        byte_sz = 0
        for raw in cleaned.split(";"):
            stmt = raw.strip()
            if not stmt:
                continue
            fm = re.match(
                r"^(uint32_t|int32_t|float|double|uint64_t|int64_t|uint16_t|int16_t)\s+\w+(?:\s*\[\s*(\d+)\s*\])?",
                stmt,
            )
            if fm:
                ct, cnt = fm.group(1), int(fm.group(2)) if fm.group(2) else 1
                sz = 8 if ct in ("double", "uint64_t", "int64_t") else (2 if "16" in ct else 4)
                byte_sz = _align_up(byte_sz, sz) + sz * cnt
        if byte_sz > 0:
            out[sname] = _align_up(byte_sz, 4)
    return out


@dataclass
class ShaderSummary:
    name: str
    path: str
    local_size: tuple[int, int, int]
    extensions: list[str]
    includes: list[str]
    bindings: list[dict[str, Any]]
    push_constant_name: str | None
    push_constant_bytes: int
    cpp_push_struct: str | None
    cpp_push_bytes: int | None
    push_parity_ok: bool | None
    shared_bytes: int
    shared_vars: list[dict[str, Any]]
    line_count: int


def inspect_shader(path: Path, cpp_sizes: dict[str, int]) -> ShaderSummary:
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = _strip_c_comments(raw)
    lines = raw.splitlines()

    ls_m = re.search(
        r"layout\s*\(\s*local_size_x\s*=\s*(\d+)(?:\s*,\s*local_size_y\s*=\s*(\d+))?(?:\s*,\s*local_size_z\s*=\s*(\d+))?\s*\)\s*in\s*;",
        cleaned,
    )
    local_size = (
        int(ls_m.group(1)),
        int(ls_m.group(2) or 1),
        int(ls_m.group(3) or 1),
    ) if ls_m else (1, 1, 1)

    extensions = re.findall(r"#extension\s+(\w+)\s*:\s*(\w+)", raw)
    ext_list = [f"{e}:{m}" for e, m in extensions]
    includes = re.findall(r'#include\s+"([^"]+)"', raw)

    # Descriptor bindings (SSBO, UBO, TLAS, sampler arrays)
    bindings: list[dict[str, Any]] = []
    bind_re = re.compile(
        r"layout\s*\(([^)]*binding\s*=\s*(\d+)[^)]*)\)\s*"
        r"(readonly\s+|writeonly\s+|coherent\s+|restrict\s+)*"
        r"(buffer|uniform)\s+"
        r"(?:(accelerationStructureEXT|sampler2D|usampler2D|isampler2D|image2D|uimage2D)\s+(\w+)(?:\s*\[\s*[^\]]*\])?\s*;"
        r"|(\w+)\s*\{)",
        flags=re.S,
    )
    for bm in bind_re.finditer(cleaned):
        qual_str = bm.group(1)
        bnum = int(bm.group(2))
        access = (bm.group(3) or "").strip() or "readwrite"
        storage = bm.group(4)
        if bm.group(5):
            kind = bm.group(5)
            bname = bm.group(6)
        else:
            kind = "UBO" if storage == "uniform" else "SSBO"
            bname = bm.group(7)
        set_m = re.search(r"set\s*=\s*(\d+)", qual_str)
        bindings.append(
            {
                "set": int(set_m.group(1)) if set_m else 0,
                "binding": bnum,
                "kind": kind,
                "access": access,
                "name": bname,
            }
        )
    bindings.sort(key=lambda d: (d["set"], d["binding"]))

    # Push constants
    pc_m = re.search(r"layout\s*\(\s*push_constant\s*\)\s*uniform\s+(\w+)\s*\{([^}]*)\}", cleaned, flags=re.S)
    pc_name = pc_m.group(1) if pc_m else None
    pc_bytes = _parse_glsl_block_std430_size(pc_m.group(2))[0] if pc_m else 0

    cpp_struct = SHADER_TO_CPP_PUSH.get(path.stem)
    cpp_bytes = cpp_sizes.get(cpp_struct) if cpp_struct else None
    parity_ok: bool | None = None
    if cpp_struct is not None and cpp_bytes is not None:
        parity_ok = pc_bytes == cpp_bytes

    # Shared memory (LDS) budget (resolve `const uint/int` dimensions as well as numeric literals)
    glsl_consts: dict[str, int] = {}
    for cm in re.finditer(r"\bconst\s+(?:u?int)\s+(\w+)\s*=\s*(\d+)u?\s*;", cleaned):
        glsl_consts[cm.group(1)] = int(cm.group(2))
    shared_vars: list[dict[str, Any]] = []
    shared_bytes = 0
    for sm in re.finditer(r"\bshared\s+(\w+)\s+(\w+)\s*(?:\[\s*([^\]]+)\s*\])?\s*;", cleaned):
        tname, vname, dim_expr = sm.group(1), sm.group(2), sm.group(3)
        base_sz, _ = GLSL_TYPE_SIZE_ALIGN.get(tname, (4, 4))
        count = 1
        if dim_expr:
            resolved_expr = re.sub(
                r"\b([A-Za-z_]\w*)\b",
                lambda m: str(glsl_consts[m.group(1)]) if m.group(1) in glsl_consts else m.group(0),
                dim_expr,
            )
            # Handle simple constant expressions like 16*16 or 256
            nums = [int(x) for x in re.findall(r"\d+", resolved_expr)]
            if "*" in resolved_expr and len(nums) >= 2:
                count = 1
                for n in nums:
                    count *= n
            elif nums:
                count = nums[0]
        vbytes = base_sz * count
        shared_bytes += vbytes
        shared_vars.append({"name": vname, "type": tname, "count": count, "bytes": vbytes})

    return ShaderSummary(
        name=path.name,
        path=str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
        local_size=local_size,
        extensions=ext_list,
        includes=includes,
        bindings=bindings,
        push_constant_name=pc_name,
        push_constant_bytes=pc_bytes,
        cpp_push_struct=cpp_struct,
        cpp_push_bytes=cpp_bytes,
        push_parity_ok=parity_ok,
        shared_bytes=shared_bytes,
        shared_vars=shared_vars,
        line_count=len(lines),
    )


def analyze_shaders(repo_root: Path = REPO_ROOT, pattern: str = "radeon-pathtracer*.comp") -> dict[str, Any]:
    cpp_sizes = parse_cpp_struct_sizes(repo_root / "plugins" / "hdRadeonPathTracer" / "pt_types.hpp")
    shader_paths = sorted((repo_root / "shaders").glob(pattern))
    summaries = [inspect_shader(p, cpp_sizes) for p in shader_paths]
    mismatches = []
    lds_warnings = []
    for s in summaries:
        if s.push_parity_ok is False:
            mismatches.append(
                {
                    "shader": s.name,
                    "glsl_bytes": s.push_constant_bytes,
                    "cpp_struct": s.cpp_push_struct,
                    "cpp_bytes": s.cpp_push_bytes,
                }
            )
        # Check duplicate bindings within a shader
        seen_b: set[tuple[int, int]] = set()
        for b in s.bindings:
            key = (b["set"], b["binding"])
            if key in seen_b:
                mismatches.append({"shader": s.name, "duplicate_binding": key})
            seen_b.add(key)
        if s.shared_bytes > 32768:
            lds_warnings.append({"shader": s.name, "shared_bytes": s.shared_bytes})
    return {
        "shader_count": len(summaries),
        "cpp_push_structs": cpp_sizes,
        "mismatches": mismatches,
        "lds_warnings": lds_warnings,
        "ok": len(mismatches) == 0,
        "shaders": [asdict(s) for s in summaries],
    }


def analyze_env_vars(repo_root: Path = REPO_ROOT, filter_pat: str = "") -> dict[str, Any]:
    scan_dirs = ["plugins", "compat", "scripts", "extensions"]
    doc_files = list((repo_root / "docs").rglob("*.md")) + [repo_root / "README.md"]
    doc_text = "\n".join(
        f.read_text(encoding="utf-8", errors="replace") for f in doc_files if f.is_file()
    )

    env_re = re.compile(r"\b((?:HD_RADEON|ISAAC_RADEON|RADEON_PT)_[A-Z0-9_]+)\b")
    hits: dict[str, list[str]] = defaultdict(list)

    valid_exts = {".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".sh", ".glsl", ".comp"}
    for dname in scan_dirs:
        base = repo_root / dname
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in valid_exts:
                continue
            if "__pycache__" in p.parts or "legacy" in p.parts:
                continue
            rel = str(p.relative_to(repo_root))
            for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                for m in env_re.finditer(line):
                    var = m.group(1)
                    if filter_pat and filter_pat.lower() not in var.lower():
                        continue
                    loc = f"{rel}:{lineno}"
                    if len(hits[var]) < 8 and loc not in hits[var]:
                        hits[var].append(loc)

    rows = []
    undocumented = []
    for var in sorted(hits):
        documented = var in doc_text
        if not documented:
            undocumented.append(var)
        rows.append({"var": var, "documented": documented, "ref_count": len(hits[var]), "refs": hits[var]})

    return {
        "total_vars": len(rows),
        "documented_count": len(rows) - len(undocumented),
        "undocumented_count": len(undocumented),
        "undocumented": undocumented,
        "vars": rows,
    }


def index_symbols(
    query: str,
    repo_root: Path = REPO_ROOT,
    lang: str = "all",
    subpath: str = "",
    limit: int = 80,
) -> list[dict[str, Any]]:
    q_re = re.compile(query, re.I) if query else None
    roots = [repo_root / subpath] if subpath else [
        repo_root / "plugins",
        repo_root / "shaders",
        repo_root / "compat",
        repo_root / "scripts",
    ]
    results: list[dict[str, Any]] = []

    def _add(kind: str, name: str, path: Path, start: int, end: int) -> None:
        if q_re and not q_re.search(name):
            return
        results.append(
            {
                "kind": kind,
                "name": name,
                "path": str(path.relative_to(repo_root)) if path.is_relative_to(repo_root) else str(path),
                "start": start,
                "end": end,
                "lines": max(1, end - start + 1),
            }
        )

    def _find_brace_end(lines: list[str], start_idx: int) -> int:
        depth = 0
        opened = False
        for idx in range(start_idx, len(lines)):
            line = lines[idx]
            for ch in line:
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
                    if opened and depth <= 0:
                        return idx + 1
        return start_idx + 1

    cpp_func_re = re.compile(
        r"^(?:static\s+|inline\s+|virtual\s+|constexpr\s+)*"
        r"[\w:<>&*\s]+?\b([A-Za-z_~]\w*(?:::[A-Za-z_~]\w*)*)\s*\([^;]*\)\s*(?:const\s*)?(?:override\s*)?\{\s*$"
    )
    cpp_type_re = re.compile(r"^(?:struct|class|enum\s+class|enum)\s+(?:alignas\([^)]+\)\s+)?(\w+)\b")
    glsl_func_re = re.compile(
        r"^(?:void|bool|int|uint|float|double|vec[234]|ivec[234]|uvec[234]|mat[34]|float16_t|f16vec[234])\s+(\w+)\s*\([^;]*\)\s*\{\s*$"
    )

    for r in roots:
        if not r.exists():
            continue
        files = [r] if r.is_file() else sorted(r.rglob("*"))
        for p in files:
            if not p.is_file() or "__pycache__" in p.parts or "legacy" in p.parts:
                continue
            ext = p.suffix
            if ext == ".py" and lang in ("all", "py"):
                try:
                    tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        kind = "class" if isinstance(node, ast.ClassDef) else "def"
                        _add(kind, node.name, p, node.lineno, getattr(node, "end_lineno", node.lineno))
            elif ext in (".cpp", ".cc", ".c", ".hpp", ".h") and lang in ("all", "cpp"):
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                for i, line in enumerate(lines):
                    tm = cpp_type_re.match(line)
                    if tm and "{" in line:
                        _add("type", tm.group(1), p, i + 1, _find_brace_end(lines, i))
                        continue
                    fm = cpp_func_re.match(line)
                    if fm and fm.group(1) not in ("if", "for", "while", "switch", "catch"):
                        _add("fn", fm.group(1), p, i + 1, _find_brace_end(lines, i))
            elif ext in (".comp", ".glsl", ".rgen", ".rchit", ".rmiss") and lang in ("all", "glsl"):
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                for i, line in enumerate(lines):
                    gm = glsl_func_re.match(line)
                    if gm:
                        _add("glsl_fn", gm.group(1), p, i + 1, _find_brace_end(lines, i))
            if len(results) >= limit * 4:
                break

    results.sort(key=lambda r: (r["path"], r["start"]))
    return results[:limit]


def audit_isaaclab_api(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    scan_roots = [repo_root / "compat", repo_root / "scripts"]
    findings: list[dict[str, Any]] = []
    guarded_keywords = ("hasattr", "except", "ImportError", "getattr", "fallback", "v3.0", "compat", "redirect")

    for base in scan_roots:
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts or "legacy" in p.parts:
                continue
            rel = str(p.relative_to(repo_root))
            # Exclude this audit script itself
            if rel.endswith("code_xray.py") or rel.endswith("upstream_diff_watch.py"):
                continue
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            for idx, line in enumerate(lines):
                stripped = line.strip()
                if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                    continue
                for sym, status, pat in ISAACLAB_DEPRECATION_PATTERNS:
                    if re.search(pat, line):
                        ctx = "\n".join(lines[max(0, idx - 4) : min(len(lines), idx + 4)])
                        guarded = any(k in ctx for k in guarded_keywords)
                        findings.append(
                            {
                                "symbol": sym,
                                "status": status,
                                "guarded": guarded,
                                "location": f"{rel}:{idx + 1}",
                                "snippet": stripped[:110],
                            }
                        )

    unguarded = [f for f in findings if not f["guarded"]]
    by_symbol: dict[str, int] = defaultdict(int)
    for f in findings:
        by_symbol[f["symbol"]] += 1
    return {
        "total_hits": len(findings),
        "unguarded_hits": len(unguarded),
        "by_symbol": dict(sorted(by_symbol.items())),
        "findings": findings,
    }


def _cmd_shaders(args: argparse.Namespace) -> int:
    report = analyze_shaders(REPO_ROOT, args.pattern)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== Shaders X-Ray ({report['shader_count']} compute shaders) ===")
        print(
            f"{'Shader':34s} {'LocalSize':>11s} {'Binds':>5s} {'Push(GLSL/C++)':>15s} {'LDS(B)':>7s} {'Lines':>6s}"
        )
        for s in report["shaders"]:
            ls = f"{s['local_size'][0]}x{s['local_size'][1]}x{s['local_size'][2]}"
            if s["cpp_push_bytes"] is not None:
                mark = "OK" if s["push_parity_ok"] else "MISMATCH!"
                push_s = f"{s['push_constant_bytes']}/{s['cpp_push_bytes']} {mark}"
            else:
                push_s = f"{s['push_constant_bytes']}/-"
            print(
                f"{s['name']:34s} {ls:>11s} {len(s['bindings']):5d} {push_s:>15s} "
                f"{s['shared_bytes']:7d} {s['line_count']:6d}"
            )
            if args.verbose:
                for b in s["bindings"]:
                    print(f"    set={b['set']} binding={b['binding']:2d} {b['kind']:22s} {b['access']:9s} {b['name']}")
        if report["mismatches"]:
            print(f"\nMISMATCHES ({len(report['mismatches'])}):", report["mismatches"])
        if report["lds_warnings"]:
            print(f"\nLDS > 32KB WARNINGS ({len(report['lds_warnings'])}):", report["lds_warnings"])
        print(f"CODE_XRAY_SHADERS={'PASS' if report['ok'] else 'FAIL'}")
    return 0 if (report["ok"] or not args.check) else 1


def _cmd_env(args: argparse.Namespace) -> int:
    report = analyze_env_vars(REPO_ROOT, args.filter)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"=== Env Vars X-Ray (total={report['total_vars']}, "
            f"documented={report['documented_count']}, undocumented={report['undocumented_count']}) ==="
        )
        for row in report["vars"]:
            if args.undocumented and row["documented"]:
                continue
            tag = "DOC" if row["documented"] else "UNDOC"
            print(f"  [{tag:5s}] {row['var']:42s} ({row['ref_count']} refs) -> {row['refs'][0]}")
    return 0


def slice_symbol(
    rel_file: str,
    symbol_query: str,
    root: Path = REPO_ROOT,
    *,
    context: int = 2,
    max_lines: int = 220,
) -> list[dict[str, Any]]:
    """Extract exact line-bounded definitions for `symbol_query` in `rel_file` (zero full-file reads)."""
    p = (root / rel_file) if not Path(rel_file).is_absolute() else Path(rel_file)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {rel_file}")
    rel = str(p.resolve().relative_to(root.resolve())) if p.resolve().is_relative_to(root.resolve()) else str(p)
    ext = p.suffix.lower()
    lang = "py" if ext == ".py" else ("glsl" if ext in (".comp", ".glsl", ".vert", ".frag") else "cpp")
    rows = index_symbols(symbol_query, root, lang=lang, subpath=rel, limit=20)
    # Prefer exact name match if present
    exact = [r for r in rows if r["name"].lower() == symbol_query.lower() or r["name"].lower().endswith(f".{symbol_query.lower()}")]
    chosen = exact if exact else rows
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    for r in chosen[:5]:
        s0 = max(1, int(r["start"]) - context)
        e0 = min(len(lines), int(r["end"]) + context)
        truncated = (e0 - s0 + 1) > max_lines
        if truncated:
            e0 = s0 + max_lines - 1
        snippet = "\n".join(f"{i:5d} | {lines[i - 1]}" for i in range(s0, e0 + 1))
        out.append(
            {
                "path": rel,
                "name": r["name"],
                "kind": r["kind"],
                "start": s0,
                "end": e0,
                "total_symbol_lines": r["lines"],
                "truncated": truncated,
                "code": snippet,
            }
        )
    return out


def repo_map(subpath: str = "", root: Path = REPO_ROOT, *, top_n: int = 25) -> dict[str, Any]:
    """Return a compact structural map (largest files + symbol counts) under `subpath`."""
    exts = {".py", ".cpp", ".hpp", ".c", ".h", ".comp", ".glsl", ".sh"}
    base = root / subpath if subpath else root
    entries: list[dict[str, Any]] = []
    skip_dirs = {".git", "_deps", ".dev-runs", "__pycache__", "build", "dist", "node_modules"}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() not in exts:
                continue
            rel = str(p.relative_to(root))
            n_lines = sum(1 for _ in p.open("rb"))
            entries.append({"path": rel, "lines": n_lines, "ext": p.suffix.lower()})
    entries.sort(key=lambda x: x["lines"], reverse=True)
    by_dir: dict[str, int] = {}
    for e in entries:
        top_dir = e["path"].split("/", 1)[0] if "/" in e["path"] else "."
        by_dir[top_dir] = by_dir.get(top_dir, 0) + e["lines"]
    return {
        "subpath": subpath or ".",
        "total_files": len(entries),
        "total_lines": sum(e["lines"] for e in entries),
        "lines_by_dir": dict(sorted(by_dir.items(), key=lambda kv: kv[1], reverse=True)),
        "largest_files": entries[:top_n],
    }


def _cmd_symbols(args: argparse.Namespace) -> int:
    rows = index_symbols(args.query, REPO_ROOT, lang=args.lang, subpath=args.path, limit=args.limit)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"=== Symbols matching {args.query!r} ({len(rows)} hits) ===")
        for r in rows:
            print(f"  {r['kind']:7s} {r['name']:44s} {r['path']}:{r['start']}-{r['end']} ({r['lines']} ln)")
    return 0


def _cmd_slice(args: argparse.Namespace) -> int:
    hits = slice_symbol(args.file, args.symbol, REPO_ROOT, context=args.context, max_lines=args.max_lines)
    if args.json:
        print(json.dumps(hits, indent=2))
        return 0 if hits else 1
    if not hits:
        print(f"No symbol matching {args.symbol!r} in {args.file}", file=sys.stderr)
        return 1
    for h in hits:
        trunc = " [TRUNCATED]" if h["truncated"] else ""
        print(f"=== {h['path']}:{h['start']}-{h['end']} ({h['kind']} {h['name']}, {h['total_symbol_lines']} ln){trunc} ===")
        print(h["code"])
    return 0


def _cmd_map(args: argparse.Namespace) -> int:
    rep = repo_map(args.path, REPO_ROOT, top_n=args.top)
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0
    print(f"=== Repo Map ({rep['subpath']}: {rep['total_files']} files, {rep['total_lines']:,} lines) ===")
    dir_summary = "  ".join(f"{k}={v:,}" for k, v in list(rep["lines_by_dir"].items())[:8])
    print(f"By dir: {dir_summary}")
    print(f"Top {len(rep['largest_files'])} largest files:")
    for e in rep["largest_files"]:
        print(f"  {e['lines']:5d}  {e['path']}")
    return 0


def _cmd_isaaclab_api(args: argparse.Namespace) -> int:
    report = audit_isaaclab_api(REPO_ROOT)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"=== Isaac Lab v3.0->v3.2 API Audit (total={report['total_hits']}, "
            f"unguarded={report['unguarded_hits']}) ==="
        )
        for sym, cnt in report["by_symbol"].items():
            print(f"  {sym:34s}: {cnt}")
        if args.verbose or report["unguarded_hits"] > 0:
            print("\nUnguarded sites (candidates for v3.1/v3.2 cleanup):")
            for f in report["findings"]:
                if not f["guarded"] or args.verbose:
                    flag = "GUARDED" if f["guarded"] else "UNGUARD"
                    print(f"  [{flag:7s}] {f['symbol']:28s} {f['location']}  {f['snippet']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cross-language codebase & contract x-ray.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("shaders", help="Inspect GLSL bindings, push constants, LDS budget & C++ parity")
    ps.add_argument("--pattern", default="radeon-pathtracer*.comp")
    ps.add_argument("--check", action="store_true", help="Exit non-zero on push-constant or binding mismatch")
    ps.add_argument("-v", "--verbose", action="store_true")
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=_cmd_shaders)

    pe = sub.add_parser("env", help="Inventory HD_RADEON_* and ISAAC_RADEON_* env vars")
    pe.add_argument("--filter", default="")
    pe.add_argument("--undocumented", action="store_true")
    pe.add_argument("--json", action="store_true")
    pe.set_defaults(func=_cmd_env)

    py = sub.add_parser("symbols", help="Fast line-range symbol search across Python/C++/GLSL")
    py.add_argument("query", nargs="?", default="")
    py.add_argument("--lang", choices=["all", "py", "cpp", "glsl"], default="all")
    py.add_argument("--path", default="")
    py.add_argument("--limit", type=int, default=60)
    py.add_argument("--json", action="store_true")
    py.set_defaults(func=_cmd_symbols)

    psl = sub.add_parser("slice", help="Extract exact line-bounded definition of a symbol without reading whole file")
    psl.add_argument("file", help="Repo-relative path to Python/C++/GLSL file")
    psl.add_argument("symbol", help="Symbol name or substring")
    psl.add_argument("--context", type=int, default=2)
    psl.add_argument("--max-lines", type=int, default=220)
    psl.add_argument("--json", action="store_true")
    psl.set_defaults(func=_cmd_slice)

    pm = sub.add_parser("map", help="Compact 1-screen structural map of files & line counts")
    pm.add_argument("path", nargs="?", default="")
    pm.add_argument("--top", type=int, default=20)
    pm.add_argument("--json", action="store_true")
    pm.set_defaults(func=_cmd_map)

    pi = sub.add_parser("isaaclab-api", help="Audit Isaac Lab v3.0->v3.2 deprecated/removed API usage")
    pi.add_argument("-v", "--verbose", action="store_true")
    pi.add_argument("--json", action="store_true")
    pi.set_defaults(func=_cmd_isaaclab_api)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
