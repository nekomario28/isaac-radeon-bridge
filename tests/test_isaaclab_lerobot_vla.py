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


if __name__ == "__main__":
    unittest.main()
