# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for internal developer efficiency tools in `scripts/devtools/`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.devtools import code_xray, exp_tracker, shader_lab, upstream_diff_watch

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_code_xray_shader_push_constant_parity() -> None:
    report = code_xray.analyze_shaders(REPO_ROOT)
    assert report["shader_count"] >= 16
    assert report["ok"] is True, f"Shader push-constant / binding mismatch: {report['mismatches']}"
    assert report["lds_warnings"] == []
    by_name = {s["name"]: s for s in report["shaders"]}
    wmma = by_name["radeon-pathtracer-neural-wmma.comp"]
    assert wmma["push_constant_bytes"] == 24
    assert wmma["cpp_push_bytes"] == 24
    assert wmma["push_parity_ok"] is True
    assert wmma["shared_bytes"] > 0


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
