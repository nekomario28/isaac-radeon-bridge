#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Fast USD/MDL UV, GeomSubset & unhandled-parameter inspector for HdRadeonPathTracer.

Works offline (text/regex scanner for `.usda`/`.mdl` directories such as
`~/.cache/ov/client/https/`) and upgrades automatically to `pxr.Usd` when run
under `./python.sh` (supporting binary `.usdc`, `.usd`, `.usdz`, and remote URLs).

Supported UV primvar names and handled MDL keys are extracted directly from
`plugins/hdRadeonPathTracer/hydra_prims.cpp` and `hydra_mdl_materialx.cpp` so
this tool never drifts from the C++ Hydra delegate.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HYDRA_PRIMS_CPP = REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "hydra_prims.cpp"
HYDRA_MDL_CPP = REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "hydra_mdl_materialx.cpp"

_SKIP_PRIMVAR_NAMES = frozenset(
    {"points", "normals", "displayColor", "displayOpacity", "primvars:displayColor", "primvars:displayOpacity"}
)


def _strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def load_covered_uv_names(prims_cpp: Path = HYDRA_PRIMS_CPP) -> tuple[set[str], set[str]]:
    """Extract primary and secondary UV primvar names covered by `hydra_prims.cpp`."""
    if not prims_cpp.is_file():
        return set(), set()
    src = prims_cpp.read_text(encoding="utf-8", errors="replace")

    def _extract_array(var_name: str) -> set[str]:
        m = re.search(rf"{var_name}\s*=\s*\{{([^}}]*)\}}", src, flags=re.S)
        if not m:
            return set()
        return {s.lower() for s in re.findall(r'"([^"]+)"', m.group(1))}

    return _extract_array("kPrimaryUvNames"), _extract_array("kSecondaryUvNames")


def load_handled_mdl_keys(mdl_cpp: Path = HYDRA_MDL_CPP) -> set[str]:
    """Extract MDL/MaterialX/UsdPreviewSurface parameter names handled in `hydra_mdl_materialx.cpp`."""
    if not mdl_cpp.is_file():
        return set()
    src = mdl_cpp.read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r'k\s*==\s*"([^"]+)"', src))


def parse_mdl_material_params(raw_src: str) -> tuple[str | None, list[tuple[str, str]]]:
    """Parse `export material Name(<params>)` with balanced parens and stripped `[[...]]`."""
    src = _strip_c_comments(raw_src)
    m = re.search(r"export\s+material\s+(\w+)\s*\(", src)
    if not m:
        return None, []
    mat_name = m.group(1)
    i = m.end()
    depth = 1
    in_str = False
    while i < len(src) and depth > 0:
        c = src[i]
        if in_str:
            if c == "\\" and i + 1 < len(src):
                i += 2
                continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    body = re.sub(r"\[\[.*?\]\]", "", src[m.end() : i], flags=re.S)
    params: list[tuple[str, str]] = []
    for pm in re.finditer(
        r"(?:uniform\s+)?(texture_2d|float4|float3|float2|float|color|bool|int)\s+(\w+)\s*=",
        body,
    ):
        params.append((pm.group(1), pm.group(2)))
    return mat_name, params


def _normalize_uv_name(name: str) -> str:
    low = name.lower()
    return low[9:] if low.startswith("primvars:") else low


def _is_uv_covered(name: str, primary_names: set[str], secondary_names: set[str]) -> bool:
    low = name.lower()
    norm = _normalize_uv_name(name)
    return low in primary_names or norm in primary_names or low in secondary_names or norm in secondary_names


def _audit_mdl_files(mdl_paths: list[Path], handled_keys: set[str]) -> dict[str, Any]:
    unhandled_tex: dict[str, set[str]] = defaultdict(set)
    unhandled_params: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_param_pairs: set[tuple[str, str, str]] = set()
    scanned = 0
    for mp in mdl_paths:
        try:
            text = mp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        mat_name, params = parse_mdl_material_params(text)
        if not mat_name:
            continue
        scanned += 1
        for ptype, pname in params:
            if pname in handled_keys:
                continue
            if ptype == "texture_2d":
                unhandled_tex[pname].add(mat_name)
            else:
                key = (pname, mat_name, ptype)
                if key not in seen_param_pairs:
                    seen_param_pairs.add(key)
                    unhandled_params[pname].append({"material": mat_name, "type": ptype})
    return {
        "mdl_files_scanned": scanned,
        "unhandled_texture_2d": {k: sorted(v) for k, v in sorted(unhandled_tex.items())},
        "unhandled_params": {k: sorted(v, key=lambda d: d["material"]) for k, v in sorted(unhandled_params.items())},
    }


def _audit_usda_text(path: Path) -> tuple[dict[tuple[str, str], int], list[dict[str, str]]]:
    uv_counts: dict[tuple[str, str], int] = defaultdict(int)
    geom_subsets: list[dict[str, str]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return uv_counts, geom_subsets
    for m in re.finditer(
        r"(?:texCoord2f|float2)\[\]\s+(primvars:[\w:]+)(?:\s*\([^)]*\))?",
        text,
    ):
        pname = m.group(1)
        if pname in _SKIP_PRIMVAR_NAMES:
            continue
        tail = text[m.end() : m.end() + 160]
        im = re.search(r'interpolation\s*=\s*"(\w+)"', tail)
        interp = im.group(1) if im else "unknown"
        uv_counts[(pname, interp)] += 1
    for gm in re.finditer(r'def\s+GeomSubset\s+"([^"]+)"', text):
        block = text[gm.end() : gm.end() + 600]
        bm = re.search(r"rel\s+material:binding\s*=\s*<([^>]+)>", block)
        if bm:
            geom_subsets.append({"subset": gm.group(1), "material": bm.group(1), "file": path.name})
    return uv_counts, geom_subsets


def _audit_dir_with_pxr(
    target_dir: Path,
    primary_names: set[str],
    secondary_names: set[str],
    handled_keys: set[str],
) -> dict[str, Any]:
    import os

    from pxr import Usd, UsdGeom, UsdShade

    usd_files = sorted(
        p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".usd", ".usda", ".usdc"}
    )
    mdl_paths = sorted(target_dir.rglob("*.mdl"))
    mesh_count = 0
    material_count = 0
    usd_opened = 0
    uv_counts: dict[tuple[str, str, str], int] = defaultdict(int)
    geom_subsets: list[dict[str, str]] = []
    unhandled_usd_mdl: dict[str, set[str]] = defaultdict(set)

    saved_fd = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        for up in usd_files:
            try:
                stage = Usd.Stage.Open(str(up), Usd.Stage.LoadNone)
            except Exception:
                continue
            if stage is None:
                continue
            usd_opened += 1
            for prim in stage.Traverse():
                if prim.IsA(UsdGeom.Mesh):
                    mesh_count += 1
                    pv_api = UsdGeom.PrimvarsAPI(prim)
                    for pv in pv_api.GetPrimvars():
                        name = pv.GetName()
                        if name in _SKIP_PRIMVAR_NAMES:
                            continue
                        tname = str(pv.GetTypeName())
                        role = pv.GetAttr().GetRoleName()
                        if "texCoord2f" in tname or role == "textureCoordinate" or "float2" in tname:
                            uv_counts[(name, pv.GetInterpolation(), role or "")] += 1
                elif prim.IsA(UsdGeom.Subset):
                    binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
                    mat_path = str(binding.GetMaterialPath()) if binding else ""
                    if mat_path:
                        geom_subsets.append({"subset": str(prim.GetPath()), "material": mat_path, "file": up.name})
                elif prim.IsA(UsdShade.Material):
                    material_count += 1
                    shader, _, _ = UsdShade.Material(prim).ComputeSurfaceSource("mdl")
                    if shader:
                        mat_name = prim.GetName()
                        for inp in shader.GetInputs():
                            base = inp.GetBaseName()
                            if base not in handled_keys:
                                unhandled_usd_mdl[base].add(mat_name)
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        os.close(devnull)

    uv_entries, flagged_uvs = _classify_uv_entries(uv_counts, primary_names, secondary_names)
    mdl_report = _audit_mdl_files(mdl_paths, handled_keys)
    return {
        "backend": "pxr.Usd-dir",
        "target": str(target_dir),
        "usd_files_opened": usd_opened,
        "mesh_count": mesh_count,
        "material_count": material_count,
        "uv_primvars": uv_entries,
        "flagged_uv_primvars": flagged_uvs,
        "geom_subset_bindings_count": len(geom_subsets),
        "geom_subset_bindings_sample": geom_subsets[:20],
        "mdl_uris_referenced": 0,
        "unhandled_usd_mdl_inputs": {k: sorted(v)[:10] for k, v in sorted(unhandled_usd_mdl.items())},
        **mdl_report,
    }


def _classify_uv_entries(
    uv_counts: dict[tuple[str, str, str], int],
    primary_names: set[str],
    secondary_names: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    uv_entries = []
    flagged_uvs = []
    for (name, interp, role), count in sorted(uv_counts.items()):
        covered = _is_uv_covered(name, primary_names, secondary_names)
        role_fallback = role.lower() == "texturecoordinate"
        entry = {
            "name": name,
            "interpolation": interp,
            "role": role,
            "count": count,
            "covered_by_name": covered,
            "covered_by_role": role_fallback,
        }
        uv_entries.append(entry)
        if not covered and not role_fallback:
            flagged_uvs.append(entry)
    return uv_entries, flagged_uvs


def _audit_with_pxr(
    stage_uri: str,
    primary_names: set[str],
    secondary_names: set[str],
    handled_keys: set[str],
) -> dict[str, Any]:
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(stage_uri, Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError(f"pxr.Usd.Stage.Open failed: {stage_uri}")

    mesh_count = 0
    material_count = 0
    uv_counts: dict[tuple[str, str, str], int] = defaultdict(int)
    geom_subsets: list[dict[str, str]] = []
    mdl_uris: set[str] = set()
    unhandled_usd_mdl: dict[str, set[str]] = defaultdict(set)

    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh_count += 1
            pv_api = UsdGeom.PrimvarsAPI(prim)
            for pv in pv_api.GetPrimvars():
                name = pv.GetName()
                if name in _SKIP_PRIMVAR_NAMES:
                    continue
                tname = str(pv.GetTypeName())
                role = pv.GetAttr().GetRoleName()
                if "texCoord2f" in tname or role == "textureCoordinate" or "float2" in tname:
                    interp = pv.GetInterpolation()
                    uv_counts[(name, interp, role or "")] += 1
        elif prim.IsA(UsdGeom.Subset):
            binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
            mat_path = str(binding.GetMaterialPath()) if binding else ""
            if mat_path:
                geom_subsets.append({"subset": str(prim.GetPath()), "material": mat_path})
        elif prim.IsA(UsdShade.Material):
            material_count += 1
            mat = UsdShade.Material(prim)
            shader, _, _ = mat.ComputeSurfaceSource("mdl")
            if shader:
                asset = shader.GetSourceAsset("mdl")
                resolved = asset.resolvedPath or asset.path
                if resolved and resolved.endswith(".mdl"):
                    mdl_uris.add(resolved)
                mat_name = prim.GetName()
                for inp in shader.GetInputs():
                    base = inp.GetBaseName()
                    if base not in handled_keys:
                        unhandled_usd_mdl[base].add(mat_name)

    uv_entries = []
    flagged_uvs = []
    for (name, interp, role), count in sorted(uv_counts.items()):
        covered = _is_uv_covered(name, primary_names, secondary_names)
        role_fallback = role.lower() == "texturecoordinate"
        entry = {
            "name": name,
            "interpolation": interp,
            "role": role,
            "count": count,
            "covered_by_name": covered,
            "covered_by_role": role_fallback,
        }
        uv_entries.append(entry)
        if not covered and not role_fallback:
            flagged_uvs.append(entry)

    local_mdls = [Path(u) for u in sorted(mdl_uris) if Path(u).is_file()]
    mdl_report = _audit_mdl_files(local_mdls, handled_keys)
    return {
        "backend": "pxr.Usd",
        "target": stage_uri,
        "mesh_count": mesh_count,
        "material_count": material_count,
        "uv_primvars": uv_entries,
        "flagged_uv_primvars": flagged_uvs,
        "geom_subset_bindings_count": len(geom_subsets),
        "geom_subset_bindings_sample": geom_subsets[:20],
        "mdl_uris_referenced": len(mdl_uris),
        "unhandled_usd_mdl_inputs": {k: sorted(v)[:10] for k, v in sorted(unhandled_usd_mdl.items())},
        **mdl_report,
    }


def audit_target(
    target: str,
    *,
    use_pxr: bool | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Audit a USD/USDA/USDC/MDL file, directory, or Omniverse URL."""
    primary_names, secondary_names = load_covered_uv_names(
        repo_root / "plugins" / "hdRadeonPathTracer" / "hydra_prims.cpp"
    )
    handled_keys = load_handled_mdl_keys(
        repo_root / "plugins" / "hdRadeonPathTracer" / "hydra_mdl_materialx.cpp"
    )
    is_url = "://" in target
    target_path = Path(target) if not is_url else None

    pxr_available = False
    if use_pxr is not False:
        try:
            import pxr.Usd  # noqa: F401

            pxr_available = True
        except Exception:
            pxr_available = False

    if target_path and target_path.is_dir() and pxr_available:
        return _audit_dir_with_pxr(target_path, primary_names, secondary_names, handled_keys)

    if (is_url or (target_path and target_path.is_file() and target_path.suffix.lower() in {".usd", ".usda", ".usdc", ".usdz"})) and pxr_available:
        return _audit_with_pxr(target, primary_names, secondary_names, handled_keys)

    # Offline text/regex scanner for files or directories (e.g. ~/.cache/ov/client/https/)
    if is_url:
        raise RuntimeError(f"URL audit requires pxr.Usd (run via ./python.sh): {target}")
    if target_path is None or not target_path.exists():
        raise FileNotFoundError(f"Target not found: {target}")

    warnings: list[str] = []
    if target_path.is_file():
        if target_path.suffix.lower() in {".usdc", ".usdz"}:
            warnings.append("Binary USD requires pxr.Usd (run via ./python.sh) for mesh/UV inspection.")
            mdl_paths: list[Path] = []
            usda_paths: list[Path] = []
        elif target_path.suffix.lower() == ".mdl":
            mdl_paths = [target_path]
            usda_paths = []
        else:
            mdl_paths = []
            usda_paths = [target_path]
    else:
        mdl_paths = sorted(target_path.rglob("*.mdl"))
        usda_paths = sorted(target_path.rglob("*.usda"))
        if any(target_path.rglob("*.usdc")) or any(target_path.rglob("*.usd")):
            if not pxr_available:
                warnings.append("Binary .usd/.usdc files skipped offline; run via ./python.sh for full pxr.Usd mesh/UV scan.")

    uv_counts: dict[tuple[str, str], int] = defaultdict(int)
    geom_subsets: list[dict[str, str]] = []
    for up in usda_paths:
        u_c, gs = _audit_usda_text(up)
        for k, v in u_c.items():
            uv_counts[k] += v
        geom_subsets.extend(gs)

    uv_entries = []
    flagged_uvs = []
    for (name, interp), count in sorted(uv_counts.items()):
        covered = _is_uv_covered(name, primary_names, secondary_names)
        entry = {
            "name": name,
            "interpolation": interp,
            "role": "",
            "count": count,
            "covered_by_name": covered,
            "covered_by_role": False,
        }
        uv_entries.append(entry)
        if not covered:
            flagged_uvs.append(entry)

    mdl_report = _audit_mdl_files(mdl_paths, handled_keys)
    return {
        "backend": "offline-regex",
        "target": str(target_path),
        "usda_files_scanned": len(usda_paths),
        "uv_primvars": uv_entries,
        "flagged_uv_primvars": flagged_uvs,
        "geom_subset_bindings_count": len(geom_subsets),
        "geom_subset_bindings_sample": geom_subsets[:20],
        "warnings": warnings,
        **mdl_report,
    }


def format_table(report: dict[str, Any]) -> str:
    lines = [
        f"USD-AUDIT [{report['backend']}] target={report['target']}",
    ]
    if "mesh_count" in report:
        if "usd_files_opened" in report:
            lines.append(
                f"  usd_opened={report['usd_files_opened']} meshes={report['mesh_count']} "
                f"materials={report['material_count']} geom_subsets={report['geom_subset_bindings_count']} "
                f"mdl_scanned={report['mdl_files_scanned']}"
            )
        else:
            lines.append(
                f"  meshes={report['mesh_count']} materials={report['material_count']} "
                f"geom_subsets={report['geom_subset_bindings_count']} mdl_refs={report['mdl_uris_referenced']} "
                f"local_mdl_scanned={report['mdl_files_scanned']}"
            )
    else:
        lines.append(
            f"  usda_scanned={report.get('usda_files_scanned', 0)} mdl_scanned={report['mdl_files_scanned']} "
            f"geom_subsets={report['geom_subset_bindings_count']}"
        )
    for w in report.get("warnings", []):
        lines.append(f"  WARN: {w}")
    if report["uv_primvars"]:
        lines.append("  UV primvars:")
        for u in report["uv_primvars"]:
            flag = "OK" if (u["covered_by_name"] or u["covered_by_role"]) else "FLAG"
            role = f" role={u['role']}" if u.get("role") else ""
            lines.append(f"    [{flag}] {u['name']} ({u['interpolation']}{role}) x{u['count']}")
    else:
        lines.append("  UV primvars: (none found)")
    if report["unhandled_texture_2d"]:
        lines.append("  Unhandled MDL texture_2d params:")
        for k, mats in report["unhandled_texture_2d"].items():
            lines.append(f"    {k}: {', '.join(mats)}")
    if report["unhandled_params"]:
        lines.append("  Unhandled MDL non-texture params:")
        for k, items in report["unhandled_params"].items():
            mats = ", ".join(f"{d['material']}({d['type']})" for d in items[:6])
            extra = f" (+{len(items) - 6})" if len(items) > 6 else ""
            lines.append(f"    {k}: {mats}{extra}")
    if report.get("unhandled_usd_mdl_inputs"):
        lines.append("  Unhandled USD MDL shader inputs:")
        for k, mats in report["unhandled_usd_mdl_inputs"].items():
            lines.append(f"    {k}: {', '.join(mats)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", help="USD/USDA/USDC/MDL file, directory, or URL")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    ap.add_argument("--offline", action="store_true", help="Force offline text/regex scanner")
    args = ap.parse_args(argv)
    rep = audit_target(args.target, use_pxr=False if args.offline else None)
    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        print(format_table(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
