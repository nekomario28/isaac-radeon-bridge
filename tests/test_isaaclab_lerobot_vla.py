# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for the kitless Isaac Lab + LeRobot visuomotor ACT demo."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "demo-isaaclab-lerobot-vla.py"


def _load_vla_module():
    name = "demo_isaaclab_lerobot_vla_testmod"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@unittest.skipIf(torch is None, "torch is not installed in this interpreter")
class TestIsaacLabLeRobotVla(unittest.TestCase):
    def test_spatial_softmax_localizes_peak(self) -> None:
        mod = _load_vla_module()
        ssm = mod.SpatialSoftmax2d(temperature=0.2)
        feat = torch.full((2, 4, 8, 8), -10.0)
        # Channel 0 peaks at bottom-right (x=+1, y=+1); channel 1 peaks at top-left (x=-1, y=-1)
        feat[:, 0, 7, 7] = 10.0
        feat[:, 1, 0, 0] = 10.0
        coords = ssm(feat).detach()
        self.assertEqual(tuple(coords.shape), (2, 8))
        self.assertGreater(float(coords[0, 0]), 0.95)
        self.assertGreater(float(coords[0, 4]), 0.95)
        self.assertLess(float(coords[0, 1]), -0.95)
        self.assertLess(float(coords[0, 5]), -0.95)

    def test_visuomotor_act_policy_forward_backward_and_state_dropout(self) -> None:
        mod = _load_vla_module()
        cfg = mod.PolicyConfig(img_size=64, state_dim=9, action_dim=8, chunk_size=12, d_model=64, nhead=4, num_layers=1)
        model = mod.VisuomotorACTPolicy(cfg)
        rgb = torch.rand(4, 3, 64, 64)
        st = torch.randn(4, 9)

        model.train()
        out = model(rgb, st, state_drop_prob=0.5)
        self.assertEqual(tuple(out.shape), (4, 12, 8))
        self.assertTrue(bool(torch.isfinite(out).all()))
        out.pow(2).mean().backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and bool(torch.isfinite(g).all()) for g in grads))

        model.eval()
        with torch.no_grad():
            out_eval = model(rgb, st)
        self.assertEqual(tuple(out_eval.shape), (4, 12, 8))

    def test_visuomotor_act_policy_two_camera_wrist_fusion(self) -> None:
        mod = _load_vla_module()
        cfg = mod.PolicyConfig(
            img_size=64, state_dim=9, action_dim=8, chunk_size=10, d_model=64, nhead=4, num_layers=1, use_wrist_cam=True
        )
        model = mod.VisuomotorACTPolicy(cfg)
        top = torch.rand(3, 3, 64, 64)
        wrist = torch.rand(3, 3, 64, 64)
        st = torch.randn(3, 9)

        model.train()
        out = model(top, st, state_drop_prob=0.5, wrist_nchw=wrist)
        self.assertEqual(tuple(out.shape), (3, 10, 8))
        self.assertTrue(bool(torch.isfinite(out).all()))
        out.pow(2).mean().backward()
        self.assertIsNotNone(model.wrist_cam_emb.grad)
        self.assertTrue(bool(torch.isfinite(model.wrist_cam_emb.grad).all()))

    def test_look_at_glsl_batch_handles_degenerate_up_without_singular_matrix(self) -> None:
        mod = _load_vla_module()
        eyes = np.array([[0.5, 0.0, 0.6], [0.4, 0.1, 0.5]], dtype=np.float64)
        targets = np.array([[0.5, 0.0, 0.4], [0.4, 0.1, 0.3]], dtype=np.float64)
        ups = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        inv_vs, inv_ps, vps = mod._look_at_glsl_zup_batch(eyes, targets, ups, 128, 128)
        self.assertEqual(inv_vs.shape, (2, 16))
        self.assertEqual(inv_ps.shape, (2, 16))
        self.assertEqual(vps.shape, (2, 16))
        self.assertTrue(np.all(np.isfinite(inv_vs)))
        self.assertTrue(np.all(np.isfinite(vps)))

    def test_lerobot_dataset_roundtrip_and_cpu_training(self) -> None:
        mod = _load_vla_module()
        rng = np.random.default_rng(7)
        episodes = []
        for _ in range(3):
            t_len = 10
            episodes.append(
                {
                    "observation.images.top": rng.integers(0, 256, size=(t_len, 64, 64, 3), dtype=np.uint8),
                    "observation.state": rng.normal(size=(t_len, 9)).astype(np.float32),
                    "action": rng.normal(size=(t_len, 8)).astype(np.float32),
                    "cube_init_xy": np.array([0.45, 0.02], dtype=np.float32),
                    "final_cube_z": 0.57,
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "dataset_lerobot"
            info = mod.save_lerobot_dataset(ds_dir, episodes, fps=30)
            self.assertEqual(info["total_episodes"], 3)
            self.assertEqual(info["total_frames"], 30)
            for rel in ("meta/info.json", "meta/stats.json", "meta/tasks.jsonl", "meta/episodes.jsonl"):
                self.assertTrue((ds_dir / rel).is_file())
            loaded_eps, loaded_info, loaded_stats = mod.load_lerobot_dataset(ds_dir)
            self.assertEqual(len(loaded_eps), 3)
            self.assertEqual(loaded_info["robot_type"], "franka_panda")
            self.assertEqual(len(loaded_stats["action"]["mean"]), 8)

            ckpt = tmp_path / "policy.pt"
            res = mod.train_visuomotor_policy(
                ds_dir,
                ckpt,
                epochs=2,
                batch_size=8,
                chunk_size=6,
                lr=1e-3,
                device="cpu",
            )
            self.assertTrue(ckpt.is_file())
            self.assertEqual(res["samples"], 30)
            self.assertEqual(res["epochs"], 2)
            blob = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(blob["cfg"]["chunk_size"], 6)
            self.assertEqual(json.loads((ds_dir / "meta" / "info.json").read_text(encoding="utf-8"))["total_frames"], 30)

            hf_dir = tmp_path / "hf_bundle"
            exp = mod.export_hf_bundle(
                ckpt,
                hf_dir,
                collect_metrics={"episodes": 3, "attempted": 3, "expert_success_rate": 1.0, "total_frames": 30, "wall_s": 1.0},
                eval_metrics={"held_out_episodes": 4, "success_count": 4, "success_rate": 1.0, "mean_lift_delta_m": 0.15, "policy_infer_ms": 2.5},
                repo_id="nekomario28/isaac-radeon-franka-act-demo",
            )
            self.assertEqual(set(exp["files"]), {"README.md", "config.json", "metrics.json", "model.pt", "stats.json"})
            cfg_json = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
            self.assertFalse(cfg_json["privileged_object_pose_input"])
            self.assertEqual(cfg_json["policy_type"], "visuomotor_act")
            self.assertIn("100.0%", (hf_dir / "README.md").read_text(encoding="utf-8"))

    def test_wrist_cam_npz_and_parquet_dataset_roundtrip(self) -> None:
        mod = _load_vla_module()
        rng = np.random.default_rng(11)
        episodes = []
        for _ in range(2):
            t_len = 6
            episodes.append(
                {
                    "observation.images.top": rng.integers(0, 256, size=(t_len, 32, 32, 3), dtype=np.uint8),
                    "observation.images.wrist": rng.integers(0, 256, size=(t_len, 32, 32, 3), dtype=np.uint8),
                    "observation.state": rng.normal(size=(t_len, 9)).astype(np.float32),
                    "action": rng.normal(size=(t_len, 8)).astype(np.float32),
                    "cube_init_xy": np.array([0.45, -0.02], dtype=np.float32),
                    "final_cube_z": 0.58,
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1) NPZ with wrist cam
            npz_dir = tmp_path / "ds_npz"
            info_npz = mod.save_lerobot_dataset(npz_dir, episodes, fps=30, dataset_format="npz")
            self.assertIn("observation.images.wrist", info_npz["features"])
            loaded_npz, _, _ = mod.load_lerobot_dataset(npz_dir)
            self.assertEqual(len(loaded_npz), 2)
            self.assertEqual(loaded_npz[0]["observation.images.wrist"].shape, (6, 32, 32, 3))

            # 2) Official LeRobot Parquet+MP4 (or pyarrow fallback if lerobot absent)
            try:
                import pyarrow  # noqa: F401
                has_parquet = True
            except ImportError:
                has_parquet = False
            if has_parquet:
                lr_dir = tmp_path / "ds_lerobot"
                info_lr = mod.save_lerobot_dataset(lr_dir, episodes, fps=30, dataset_format="lerobot")
                self.assertEqual(info_lr["total_episodes"], 2)
                self.assertEqual(info_lr["total_frames"], 12)
                self.assertTrue(list((lr_dir / "data").rglob("*.parquet")))
                loaded_lr, _, _ = mod.load_lerobot_dataset(lr_dir)
                self.assertEqual(len(loaded_lr), 2)
                self.assertEqual(loaded_lr[0]["observation.images.top"].shape, (6, 32, 32, 3))
                self.assertEqual(loaded_lr[0]["observation.images.wrist"].shape, (6, 32, 32, 3))

    def test_export_hf_bundle_smolvla_directory_layout(self) -> None:
        mod = _load_vla_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sm_dir = tmp_path / "smolvla_ckpt"
            (sm_dir / "tokenizer").mkdir(parents=True)
            (sm_dir / "config.json").write_text(json.dumps({"type": "smolvla", "chunk_size": 20}), encoding="utf-8")
            (sm_dir / "model.safetensors").write_bytes(b"stub")
            (sm_dir / "policy_preprocessor.json").write_text("{}", encoding="utf-8")
            (sm_dir / "policy_postprocessor.json").write_text("{}", encoding="utf-8")
            (sm_dir / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
            (sm_dir / "train_metrics.json").write_text(
                json.dumps(
                    {
                        "policy_type": "smolvla",
                        "pretrained_base": "lerobot/smolvla_base",
                        "total_params": 450046176,
                        "trainable_params": 99880992,
                        "train_steps": 1200,
                        "batch_size": 16,
                        "chunk_size": 20,
                        "peak_vram_gb": 4.32,
                        "use_wrist_cam": True,
                        "first_loss": 0.8,
                        "final_loss": 0.03,
                        "train_s": 600.0,
                        "device_name": "AMD Radeon RX 7800 XT",
                    }
                ),
                encoding="utf-8",
            )
            hf_dir = tmp_path / "hf_smolvla"
            exp = mod.export_hf_bundle(
                sm_dir,
                hf_dir,
                eval_metrics={"held_out_episodes": 16, "success_count": 15, "success_rate": 0.9375, "mean_lift_delta_m": 0.16, "policy_infer_ms": 42.0},
                repo_id="nekomario28/isaac-radeon-franka-smolvla-demo",
            )
            self.assertIn("model.safetensors", exp["files"])
            self.assertTrue((hf_dir / "tokenizer" / "tokenizer.json").is_file())
            readme = (hf_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("library_name: lerobot", readme)
            self.assertIn("lerobot/smolvla_base", readme)
            self.assertIn("93.8%", readme)

    def test_cli_arg_parser_subcommands_and_flags(self) -> None:
        mod = _load_vla_module()
        ap = mod._build_arg_parser()
        a1 = ap.parse_args(["eval", "--ckpt", "/tmp/m.pt", "--eval-batches", "3"])
        self.assertEqual(a1.stage, "eval")
        self.assertEqual(a1.ckpt, Path("/tmp/m.pt"))
        self.assertEqual(a1.eval_batches, 3)
        a2 = ap.parse_args(["--all", "--export-hf-dir", "/tmp/hf", "--no-temporal-ensemble"])
        self.assertTrue(a2.all)
        self.assertEqual(a2.export_hf_dir, Path("/tmp/hf"))
        self.assertTrue(a2.no_temporal_ensemble)
        a3 = ap.parse_args(
            ["all", "--policy", "smolvla", "--wrist-cam", "--format", "lerobot", "--train-steps", "800", "--no-vision-cache"]
        )
        self.assertEqual(a3.policy, "smolvla")
        self.assertTrue(a3.wrist_cam)
        self.assertEqual(a3.format, "lerobot")
        self.assertEqual(a3.train_steps, 800)
        self.assertTrue(a3.no_vision_cache)

    def test_video_io_vaapi_and_libx264_command_builder(self) -> None:
        from vla_demo.video_io import build_ffmpeg_video_cmd

        cmd_sw, label_sw = build_ffmpeg_video_cmd(Path("/tmp/out.mp4"), 1280, 720, fps=30, encoder="libx264")
        self.assertEqual(label_sw, "libx264")
        self.assertIn("libx264", cmd_sw)
        self.assertIn("+faststart", cmd_sw)

        cmd_auto, label_auto = build_ffmpeg_video_cmd(Path("/tmp/out.mp4"), 1280, 720, fps=30, encoder="auto")
        self.assertTrue(label_auto == "libx264" or label_auto.startswith("h264_vaapi ("))
        self.assertIn("+faststart", cmd_auto)

    def test_sdpa_gqa_matches_eager_attention_and_aotriton_default(self) -> None:
        from types import SimpleNamespace
        from vla_demo.smolvla_trainer import _vision_cache_key, sdpa_attention_forward

        torch.manual_seed(0)
        bsz, seq_q, seq_k, nh, nkv, hd = 2, 5, 9, 15, 5, 64
        vwe = SimpleNamespace(num_attention_heads=nh, num_key_value_heads=nkv)
        q = torch.randn(bsz, seq_q, nh, hd)
        k = torch.randn(bsz, seq_k, nkv, hd)
        v = torch.randn(bsz, seq_k, nkv, hd)
        mask = torch.ones(bsz, seq_q, seq_k, dtype=torch.bool)
        mask[:, :, -2:] = False

        out_sdpa = sdpa_attention_forward(vwe, mask, bsz, hd, q, k, v)
        # Reference eager GQA attention
        k_exp = k[:, :, :, None, :].expand(bsz, seq_k, nkv, nh // nkv, hd).reshape(bsz, seq_k, nh, hd)
        v_exp = v[:, :, :, None, :].expand(bsz, seq_k, nkv, nh // nkv, hd).reshape(bsz, seq_k, nh, hd)
        att = torch.matmul(q.transpose(1, 2), k_exp.transpose(1, 2).transpose(2, 3)) * (hd**-0.5)
        att = torch.where(mask[:, None, :, :], att, torch.finfo(att.dtype).min)
        out_ref = torch.matmul(torch.softmax(att, dim=-1), v_exp.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(bsz, seq_q, nh * hd)
        self.assertLess(float((out_sdpa - out_ref).abs().max()), 1e-5)

        # Deterministic vision cache key
        cams = {"observation.images.top": torch.zeros((4, 3, 16, 16), dtype=torch.uint8)}
        k1 = _vision_cache_key("lerobot/smolvla_base", cams, (512, 512))
        k2 = _vision_cache_key("lerobot/smolvla_base", cams, (512, 512))
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 16)

        # Global AOTriton default in run-isaaclab-radeon.sh ensure_ready()
        sh_src = (REPO_ROOT / "scripts" / "run-isaaclab-radeon.sh").read_text(encoding="utf-8")
        ensure_block = sh_src.split("ensure_ready()", 1)[1].split("cmd=", 1)[0]
        self.assertIn("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", ensure_block)


if __name__ == "__main__":
    unittest.main()
