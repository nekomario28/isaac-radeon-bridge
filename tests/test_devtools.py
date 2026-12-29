# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for internal developer efficiency tools in `scripts/devtools/`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from scripts.devtools import code_xray, dev_ops, exp_tracker, shader_lab, sync_receipts, upstream_diff_watch, usd_audit, wmma_export

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_code_xray_shader_push_constant_parity() -> None:
    report = code_xray.analyze_shaders(REPO_ROOT)
    assert report["shader_count"] >= 23
    assert report["ok"] is True, f"Shader push-constant / binding mismatch: {report['mismatches']}"
    assert report["lds_warnings"] == []
    by_name = {s["name"]: s for s in report["shaders"]}
    wmma = by_name["radeon-pathtracer-neural-wmma.comp"]
    assert wmma["push_constant_bytes"] == 24
    assert wmma["cpp_push_bytes"] == 24
    assert wmma["push_parity_ok"] is True
    assert wmma["shared_bytes"] > 0
    gbuf = by_name["radeon-pathtracer-gbuf-primary.comp"]
    assert gbuf["push_constant_bytes"] == 16 and gbuf["cpp_push_bytes"] == 16 and gbuf["push_parity_ok"] is True
    rr = by_name["radeon-pathtracer-wmma-rr.comp"]
    assert rr["push_constant_bytes"] == 32 and rr["cpp_push_bytes"] == 32 and rr["push_parity_ok"] is True
    for name, sz in (
        ("radeon-pathtracer-gs-project.comp", 32),
        ("radeon-pathtracer-gs-prefix.comp", 16),
        ("radeon-pathtracer-gs-bin.comp", 16),
        ("radeon-pathtracer-gs-raster.comp", 48),
    ):
        assert by_name[name]["push_constant_bytes"] == sz and by_name[name]["push_parity_ok"] is True


def test_code_xray_env_symbols_and_isaaclab_api() -> None:
    env_rep = code_xray.analyze_env_vars(REPO_ROOT, filter_pat="DENOIS")
    assert env_rep["total_vars"] >= 2
    assert any(v["var"] == "ISAAC_RADEON_PT_DENOISER" for v in env_rep["vars"])

    syms = code_xray.index_symbols("WmmaNeuralDenoiserNet", REPO_ROOT, lang="py")
    assert len(syms) == 1
    assert syms[0]["kind"] == "class"
    assert syms[0]["end"] > syms[0]["start"]

    api_rep = code_xray.audit_isaaclab_api(REPO_ROOT)
    assert "total_hits" in api_rep and "unguarded_hits" in api_rep


def test_shader_lab_scenes_metrics_and_ab_sheet(tmp_path: Path) -> None:
    for sname in ("cornell", "warehouse_like", "robotics_table"):
        sc = shader_lab.build_scene(sname)
        assert len(sc["mats"]) >= 6
        assert len(sc["geoms"]) >= 8
        assert len(sc["lights"]) >= 1
        assert len(sc["rois"]) >= 3

    # Synthetic images for deterministic metric & 4-panel sheet validation (no GPU needed)
    h, w = 96, 128
    gt = np.full((h, w, 3), 120, dtype=np.uint8)
    rng = np.random.default_rng(7)
    noisy_a = np.clip(gt.astype(np.int32) + rng.integers(-18, 19, size=gt.shape), 0, 255).astype(np.uint8)
    clean_b = np.clip(gt.astype(np.int32) + rng.integers(-4, 5, size=gt.shape), 0, 255).astype(np.uint8)

    ma = shader_lab.evaluate_against_gt(noisy_a, gt, {"mid": (0.2, 0.8, 0.2, 0.8)})
    mb = shader_lab.evaluate_against_gt(clean_b, gt, {"mid": (0.2, 0.8, 0.2, 0.8)})
    assert mb["psnr"] > ma["psnr"] + 8.0
    assert mb["lap_mean"] < ma["lap_mean"]

    stab = shader_lab.compute_temporal_stability([noisy_a, clean_b, gt])
    assert stab["temporal_l1"] > 0.0
    assert stab["temporal_hf_delta"] > 0.0

    if importlib.util.find_spec("PIL") is not None:
        sheet = shader_lab.build_ab_comparison_sheet(
            noisy_a,
            clean_b,
            label_a="noisy",
            label_b="clean",
            zoom_roi=(0.25, 0.75, 0.25, 0.75),
            summary_lines=["Unit test A/B sheet"],
            out_path=tmp_path / "ab.png",
        )
        assert sheet.is_file() and sheet.stat().st_size > 1000

    # Stale shader detection with synthetic include mtime bump
    sh_dir = tmp_path / "shaders"
    inc_dir = sh_dir / "include"
    pl_dir = tmp_path / "plugin"
    inc_dir.mkdir(parents=True)
    pl_dir.mkdir(parents=True)
    src = sh_dir / "radeon-pathtracer-demo.comp"
    inc = inc_dir / "common.glsl"
    src.write_text("// shader", encoding="utf-8")
    inc.write_text("// inc", encoding="utf-8")
    assert shader_lab.find_stale_shaders(sh_dir, pl_dir) == [src]
    spv = pl_dir / "radeon-pathtracer-demo.comp.spv"
    spv.write_bytes(b"spv")
    assert shader_lab.find_stale_shaders(sh_dir, pl_dir) == []
    assert shader_lab.find_stale_shaders(sh_dir, pl_dir, force_all=True) == [src]


def test_upstream_diff_watch_snapshot_and_diff() -> None:
    snap = upstream_diff_watch.collect_snapshot(REPO_ROOT)
    assert snap["zluda"]["master_pr_patch_count"] >= 10
    assert "ISAAC_RADEON_DISABLE_CUDA134_EXPORT_TABLE_FALLBACK" in snap["zluda"]["shim_disable_guards"]

    # Mutated copy verifies diff detector catches version bumps & removals cleanly
    snap2 = json.loads(json.dumps(snap))
    snap2["isaac7_venv"] = {
        "present": True,
        "venv": "/tmp/fake",
        "packages": {"ovphysx": {"version": "0.9.0", "libPhysXGpu_64_sha256": "deadbeef"}},
    }
    snap2["zluda"]["master_pr_patches"].append("0099-new.patch")
    d = upstream_diff_watch.diff_snapshots(snap, snap2)
    assert d["change_count"] >= 2
    assert any(c["key"] == "master_pr_patches" for c in d["changes"])

    offline_rows = upstream_diff_watch.query_upstream_prs(offline=True)
    assert len(offline_rows) >= 12
    assert all(r["state"] == "OFFLINE" for r in offline_rows)


def test_exp_tracker_record_list_diff_best(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    markers = exp_tracker.extract_json_markers('noise\nSHADER_LAB_BENCH={"psnr": 29.1, "ms": 11.4}\n')
    assert markers["SHADER_LAB_BENCH"]["psnr"] == 29.1

    r1 = exp_tracker.append_run(
        tag="wmma-v2",
        name="baseline-v1",
        metrics={"psnr": 29.1, "lap8": 7.57, "ms": 11.46},
        ledger_path=ledger,
        repo_root=REPO_ROOT,
    )
    r2 = exp_tracker.append_run(
        tag="wmma-v2",
        name="candidate-v2",
        metrics={"psnr": 30.8, "lap8": 5.90, "ms": 12.10},
        ledger_path=ledger,
        repo_root=REPO_ROOT,
    )
    loaded = exp_tracker.load_runs(ledger)
    assert [r["id"] for r in loaded] == ["r0001", "r0002"]

    d = exp_tracker.diff_runs(r1, r2)
    by_m = {row["metric"]: row for row in d["rows"]}
    assert by_m["psnr"]["delta"] == 1.7
    assert by_m["lap8"]["delta"] == -1.67


def test_code_xray_slice_and_map() -> None:
    hits = code_xray.slice_symbol("scripts/devtools/dev_ops.py", "filter_output", REPO_ROOT, max_lines=60)
    assert len(hits) == 1
    assert hits[0]["name"] == "filter_output"
    assert "def filter_output(" in hits[0]["code"]

    rmap = code_xray.repo_map("scripts/devtools", REPO_ROOT, top_n=10)
    assert rmap["total_files"] >= 6
    assert rmap["total_lines"] > 1000
    assert any(e["path"].endswith("dev_ops.py") for e in rmap["largest_files"])


def test_dev_ops_quiet_filter_check_planner_and_brief() -> None:
    raw = (
        "MESA_VK_DEVICE_SELECT=1002:747e!\n"
        "I: Initializing Version 2.74.0\n"
        "UserWarning: Flash Efficient attention on Current AMD GPU is still experimental.\n"
        "  attn_output = scaled_dot_product_attention(\n"
        "DEV_AUDIT=PASS\n"
    )
    kept, dropped = dev_ops.filter_output(raw, exit_code=0)
    assert dropped == 4
    assert kept == ["DEV_AUDIT=PASS"]

    plan = dev_ops.plan_checks_for_files(
        ["shaders/radeon-pathtracer-taau.comp", "README.md", "scripts/devtools/dev_ops.py"],
        root=REPO_ROOT,
    )
    step_names = [n for n, _ in plan]
    assert "shaders-compile" in step_names
    assert "shader-xray" in step_names
    assert "receipt-sync" in step_names
    assert "pytest" in step_names
    assert "ruff" in step_names

    brief = dev_ops.build_brief(REPO_ROOT)
    assert len(brief.splitlines()) <= 35
    assert "warehouse_full_fps" in brief


def test_sync_receipts_check_and_apply_roundtrip(tmp_path: Path) -> None:
    # Live repo check must pass cleanly
    live = sync_receipts.run_sync(REPO_ROOT, apply=False)
    assert live["spans_matched"] >= 2
    assert live["drift_count"] == 0

    # Drift detection + apply roundtrip on synthetic doc
    rec_dir = tmp_path / "benchmarks"
    rec_dir.mkdir()
    (rec_dir / "receipts.json").write_text(
        json.dumps({"updated": "2026-12-29", "receipts": {"k": {"value": "100 FPS"}}, "rendered_blocks": {"b": "NEW"}}),
        encoding="utf-8",
    )
    doc = tmp_path / "README.md"
    doc.write_text("Intro <!-- RECEIPT:b -->OLD<!-- /RECEIPT -->\n", encoding="utf-8")
    r_check = sync_receipts.run_sync(tmp_path, files=["README.md"], apply=False)
    assert r_check["drift_count"] == 1
    r_apply = sync_receipts.run_sync(tmp_path, files=["README.md"], apply=True)
    assert r_apply["drift_count"] == 1
    assert "<!-- RECEIPT:b -->NEW<!-- /RECEIPT -->" in doc.read_text(encoding="utf-8")
    assert sync_receipts.run_sync(tmp_path, files=["README.md"], apply=False)["drift_count"] == 0


def test_wmma_export_fp16_header_and_guards(tmp_path: Path) -> None:
    out_hpp = tmp_path / "weights.hpp"
    w = np.linspace(-1.5, 1.5, 32, dtype=np.float32)
    info = wmma_export.export_wmma_weights_header(
        w,
        out_hpp,
        array_name="kTestWeights",
        count_name="kTestCount",
        func_name="getTestWeights",
        description="Unit test weights",
    )
    assert info["count"] == 32 and info["bytes_fp16"] == 64
    txt = out_hpp.read_text(encoding="utf-8")
    assert "kTestCount = 32" in txt
    assert "std::array<float, 32> kTestWeights" in txt
    assert "getTestWeights()" in txt
    assert "wmma-rr" in shader_lab.PRESETS and "alu-rr" in shader_lab.PRESETS


def test_usd_audit_offline_mdl_and_usda(tmp_path: Path) -> None:
    mdl = tmp_path / "MI_DemoMask.mdl"
    mdl.write_text(
        """
        mdl 1.3;
        export material MI_DemoMask(
            uniform texture_2d AlbedoTexture = texture_2d("./d.png", ::tex::gamma_srgb)
            [[sampler_color()]],
            uniform texture_2d MaskSelection = texture_2d("./m.png", ::tex::gamma_linear)
            [[sampler_masks()]],
            float4 CustomTint = float4(1.0, 0.5, 0.0, 1.0)
        ) = let {} in ::OmniUe4Base();
        """,
        encoding="utf-8",
    )
    usda = tmp_path / "scene.usda"
    usda.write_text(
        """
        #usda 1.0
        def Mesh "Box" {
            texCoord2f[] primvars:st_0 = [(0, 0)] (interpolation = "faceVarying")
            float2[] primvars:custom_uv = [(0, 0)] (interpolation = "vertex")
            def GeomSubset "Sub0" {
                rel material:binding = </World/Looks/Demo>
            }
        }
        """,
        encoding="utf-8",
    )
    rep = usd_audit.audit_target(str(tmp_path), use_pxr=False, repo_root=REPO_ROOT)
    assert rep["backend"] == "offline-regex"
    assert rep["mdl_files_scanned"] == 1
    assert rep["unhandled_texture_2d"] == {"MaskSelection": ["MI_DemoMask"]}
    assert "CustomTint" in rep["unhandled_params"]
    assert "AlbedoTexture" not in rep["unhandled_texture_2d"]
    assert rep["geom_subset_bindings_count"] == 1
    flagged_names = [u["name"] for u in rep["flagged_uv_primvars"]]
    assert "primvars:custom_uv" in flagged_names
    assert "primvars:st_0" not in flagged_names
    table = usd_audit.format_table(rep)
    assert "MaskSelection" in table and "primvars:custom_uv" in table
