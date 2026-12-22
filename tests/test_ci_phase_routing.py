#!/usr/bin/env python3
import re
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
        self.assertEqual(impact.classify(["tools/p22-linux-native-caps.cpp"]), ["p22"])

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
            impact.classify(["tools/p18-vulkan-async-lidar.cpp", "tools/p20-zero-copy-interop.cpp"]),
            ["p18", "p19", "p20", "p21", "p22"],
        )

    def test_self_hosted_workflows_never_trigger_on_pull_requests(self):
        """All self-hosted hardware workflows must be workflow_dispatch-only so fork PRs stay clean & safe."""
        wf_dir = ROOT / ".github" / "workflows"
        for wf in sorted(wf_dir.glob("*.yml")):
            text = wf.read_text(encoding="utf-8")
            if "runs-on: self-hosted" not in text:
                continue
            with self.subTest(workflow=wf.name):
                trigger = text[: text.index("\npermissions:")]
                self.assertNotRegex(trigger, re.compile(r"^\s*pull_request\b", re.M))
                self.assertNotRegex(trigger, re.compile(r"^\s*pull_request_target\b", re.M))
                self.assertRegex(trigger, re.compile(r"^\s*workflow_dispatch\b", re.M))

    def test_pr_workflows_are_hosted_minimal_permission_with_concurrency(self):
        """Every workflow triggered by pull_request must run on GitHub-hosted ubuntu runners with concurrency."""
        wf_dir = ROOT / ".github" / "workflows"
        pr_workflows = []
        for wf in sorted(wf_dir.glob("*.yml")):
            text = wf.read_text(encoding="utf-8")
            trigger = text[: text.index("\npermissions:")]
            if not re.search(r"^\s*pull_request\b", trigger, re.M):
                continue
            pr_workflows.append(wf.name)
            with self.subTest(workflow=wf.name):
                self.assertNotIn("runs-on: self-hosted", text)
                self.assertRegex(text, re.compile(r"^concurrency:", re.M), msg=f"{wf.name} missing concurrency block")
                self.assertRegex(
                    text,
                    re.compile(r"^permissions:\n  contents: read\b", re.M),
                    msg=f"{wf.name} must use read-only contents",
                )
        self.assertIn("ci.yml", pr_workflows)
        self.assertLessEqual(len(pr_workflows), 2, f"Unexpected PR workflows: {pr_workflows}")

    def test_p22_workflow_guards_forks_and_uses_canonical_evidence_dir(self):
        text = (ROOT / ".github" / "workflows" / WORKFLOWS["p22"]).read_text(encoding="utf-8")
        self.assertIn("github.event.pull_request.head.repo.full_name == github.repository", text)
        self.assertIn("mkdir -p .ci/p22", text)
        self.assertIn("git add -f .ci/p22", text)
        self.assertNotIn(".ci/p22-capabilities", text)

    def test_final_regression_is_manual_exact_head_sequential_and_attempt_isolated(self):
        text = (ROOT / ".github" / "workflows" / "ci-final-regression.yml").read_text(encoding="utf-8")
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

    def test_contributor_onboarding_files_present_and_valid(self):
        import tomllib

        pr_tmpl = ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"
        self.assertTrue(pr_tmpl.is_file())
        self.assertIn("run-radeon-regression-suite.sh --offline", pr_tmpl.read_text(encoding="utf-8"))

        contributing = ROOT / "CONTRIBUTING.md"
        self.assertTrue(contributing.is_file())
        self.assertIn("run-radeon-regression-suite.sh --offline", contributing.read_text(encoding="utf-8"))

        security = ROOT / "SECURITY.md"
        self.assertTrue(security.is_file())
        self.assertIn("workflow_dispatch", security.read_text(encoding="utf-8"))

        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject["tool"]["pytest"]["ini_options"]["testpaths"], ["tests"])
        self.assertIn("E9", pyproject["tool"]["ruff"]["lint"]["select"])


if __name__ == "__main__":
    unittest.main()
