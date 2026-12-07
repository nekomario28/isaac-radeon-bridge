#!/usr/bin/env python3
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ci_phase_impact as impact  # noqa: E402


WORKFLOWS = {
    "p6": "p6-live-imu.yml",
    "p7": "p7-contact.yml",
    "p8": "p8-joint-state.yml",
    "p9": "p9-effort.yml",
    "p10": "p10-base-compat.yml",
    "p11": "p11-storm-viewport.yml",
    "p12": "p12-dual-scorpion.yml",
    "p13": "p13-vulkan-compute.yml",
    "p14": "p14-vulkan-ray.yml",
    "p15": "p15-scene-ray.yml",
    "p16": "p16-persistent-scene.yml",
    "p17": "p17-scene-hardening.yml",
    "p18": "p18-async-gpu-lidar.yml",
    "p19": "p19-gpu-pointcloud.yml",
    "p20": "p20-zero-copy-interop.yml",
    "p21": "p21-deferred-retirement.yml",
    "p22": "p22-linux-native-capabilities.yml",
}


class CIPhaseImpactTests(unittest.TestCase):
    def test_independent_cpu_phase_is_local(self):
        self.assertEqual(impact.classify(["scripts/probe-p12-dual-scorpion.py"]), ["p12"])

    def test_vulkan_phase_routes_only_downstream(self):
        self.assertEqual(
            impact.classify(["tools/p18-vulkan-async-lidar.cpp"]),
            ["p18", "p19", "p20", "p21", "p22"],
        )

    def test_latest_phase_is_local(self):
        self.assertEqual(impact.classify(["tests/test_p21_review_safety.py"]), ["p21", "p22"])

    def test_p22_only_is_local(self):
        self.assertEqual(
            impact.classify(["tools/p22-linux-native-caps.cpp"]), ["p22"]
        )

    def test_shared_runtime_file_is_conservative_all(self):
        self.assertEqual(
            impact.classify(["scripts/common-env.sh"]),
            [f"p{i}" for i in range(6, 23)],
        )

    def test_root_and_nested_markdown_do_not_request_hardware(self):
        self.assertEqual(impact.classify(["README.md", "docs/research/example.md"]), [])

    def test_docs_do_not_expand_phase_change(self):
        self.assertEqual(
            impact.classify(["docs/P21_NOTES.md", "tools/p21-vulkan-retirement.cpp"]),
            ["p21", "p22"],
        )

    def test_multiple_phase_changes_union_dependency_closure(self):
        self.assertEqual(
            impact.classify(
                ["tools/p18-vulkan-async-lidar.cpp", "tools/p20-zero-copy-interop.cpp"]
            ),
            ["p18", "p19", "p20", "p21", "p22"],
        )

    def test_workflow_paths_ignore_matches_impact_map(self):
        config = impact.load_map()
        all_phases = config["hardware_phases"]
        self.assertIn("**/*.md", config["static_only_patterns"])
        for phase, filename in WORKFLOWS.items():
            with self.subTest(phase=phase):
                text = (ROOT / ".github" / "workflows" / filename).read_text(
                    encoding="utf-8"
                )
                trigger = text[: text.index("\npermissions:")]
                self.assertIn("pull_request:", trigger)
                self.assertIn("workflow_dispatch:", trigger)
                allowed = set(config["workflow_inputs"][phase])
                if "paths-ignore:" in trigger:
                    self.assertIn("'docs/**'", trigger)
                    self.assertIn("'**/*.md'", trigger)
                    for candidate in all_phases:
                        pattern = f"'**/*{candidate}*'"
                        if candidate in allowed:
                            self.assertNotIn(pattern, trigger)
                        else:
                            self.assertIn(pattern, trigger)
                else:
                    # Strict allowlist `paths:` trigger: verify it does not match docs, markdown, or unrelated phases.
                    self.assertIn("paths:", trigger)
                    self.assertNotIn("'docs/", trigger)
                    self.assertNotIn(".md'", trigger)
                    for candidate in all_phases:
                        if candidate not in allowed:
                            self.assertNotIn(candidate, trigger)

    def test_historical_workflows_ignore_p22_ros_owned_packages(self):
        for phase, filename in WORKFLOWS.items():
            if phase == "p22":
                continue
            with self.subTest(phase=phase):
                text = (ROOT / ".github" / "workflows" / filename).read_text(
                    encoding="utf-8"
                )
                trigger = text[: text.index("\npermissions:")]
                if "paths-ignore:" in trigger:
                    self.assertIn("'ros2/vulkan_buffer*/**'", trigger)
                else:
                    self.assertIn("paths:", trigger)
                    self.assertNotIn("ros2/vulkan_buffer", trigger)

    def test_legacy_p22_capability_workflow_ignores_downstream_transport(self):
        text = (ROOT / ".github" / "workflows" / WORKFLOWS["p22"]).read_text(
            encoding="utf-8"
        )
        trigger = text[: text.index("\npermissions:")]
        for path in (
            ".github/workflows/p22-rosidl-buffer-backend.yml",
            "experiments/sensory_lite/p22_ros_transport_backend.py",
            "experiments/sensory_lite/vulkan_scene_cache_p22_ros.py",
            "scripts/classify-p22-native-two-process.py",
            "scripts/probe-p22-native-two-process.py",
            "scripts/probe-p22-real-ros-two-process.py",
            "scripts/run-p22-native-two-process.sh",
            "tests/p22_scm_broker_serve.cpp",
            "tests/p22_scm_rights_broker.cpp",
            "tests/p22_vulkan_receiver_process.cpp",
            "tests/test_p22_native_two_process_contract.py",
            "tests/test_p22_real_ros_two_process_contract.py",
            "tests/test_p22_rosidl_buffer_backend_contract.py",
            "tools/p22-rosidl-export-bridge.cpp",
            "ros2/**",
        ):
            with self.subTest(path=path):
                self.assertIn(f"'{path}'", trigger)

    def test_p22_workflow_guards_forks_and_uses_canonical_evidence_dir(self):
        text = (ROOT / ".github" / "workflows" / WORKFLOWS["p22"]).read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "github.event.pull_request.head.repo.full_name == github.repository", text
        )
        self.assertIn("mkdir -p .ci/p22", text)
        self.assertIn("git add -f .ci/p22", text)
        self.assertNotIn(".ci/p22-capabilities", text)

    def test_final_regression_is_manual_exact_head_sequential_and_attempt_isolated(self):
        text = (ROOT / ".github" / "workflows" / "ci-final-regression.yml").read_text(
            encoding="utf-8"
        )
        trigger = text[: text.index("\npermissions:")]
        self.assertIn("workflow_dispatch:", trigger)
        self.assertNotIn("pull_request:", trigger)
        self.assertIn('test "$GITHUB_SHA" = "$EXPECTED_HEAD_SHA"', text)
        self.assertIn("${GITHUB_RUN_ATTEMPT}", text)
        self.assertIn("refs/heads/${temp_ref}", text)
        self.assertIn("PASS_FINAL_P6_P22_EXACT_HEAD", text)
        self.assertIn('meta.get("source_sha") != expected', text)
        self.assertIn('int(meta.get("run_id", -1)) != dispatched[phase]["run_id"]', text)
        self.assertIn('./scripts/dispatch-phase-workflow.sh "$workflow" "$TEMP_REF"', text)
        self.assertIn('gh api --method DELETE "repos/${GITHUB_REPOSITORY}/git/refs/heads/${TEMP_REF}"', text)
        for phase, filename in WORKFLOWS.items():
            with self.subTest(phase=phase):
                self.assertIn(f"'{phase}:{filename}'", text)

    def test_dispatch_helper_is_syntax_valid_and_exact_sha_filtered(self):
        helper = ROOT / "scripts" / "dispatch-phase-workflow.sh"
        subprocess.run(["bash", "-n", str(helper)], check=True)
        text = helper.read_text(encoding="utf-8")
        self.assertIn("event=workflow_dispatch", text)
        self.assertIn("head_sha ==", text)
        self.assertIn('test "$conclusion" = "success"', text)


if __name__ == "__main__":
    unittest.main()
