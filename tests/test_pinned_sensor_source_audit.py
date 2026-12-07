import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/audit-pinned-sensor-source.py"


class SensorSourceAuditTests(unittest.TestCase):
    def make_tree(self, source_text, suffix=".cpp"):
        td = tempfile.TemporaryDirectory()
        root = Path(td.name)
        ext = root / "source/extensions/isaacsim.sensors.experimental.physics"
        plugin = ext / "plugins/isaacsim.sensors.experimental.physics"
        plugin.mkdir(parents=True)
        (plugin / ("Sensor" + suffix)).write_text(source_text)
        (ext / "premake5.lua").write_text("add_cuda_dependencies()\n")
        return td, root

    def run_audit(self, root):
        cp = subprocess.run([sys.executable, str(SCRIPT), str(root)], capture_output=True, text=True, check=True)
        return json.loads(cp.stdout)

    def test_cpu_candidate_when_only_build_helper_mentions_cuda(self):
        td, root = self.make_tree("void f() {}\n")
        try:
            out = self.run_audit(root)
            self.assertTrue(out["cpu_only_rebuild_candidate"])
            self.assertEqual(out["cuda_token_hits"], [])
        finally:
            td.cleanup()

    def test_cuda_api_disables_candidate(self):
        td, root = self.make_tree("void f(){ cudaMemcpy(0,0,0,cudaMemcpyDefault); }\n")
        try:
            out = self.run_audit(root)
            self.assertFalse(out["cpu_only_rebuild_candidate"])
            self.assertTrue(out["cuda_token_hits"])
        finally:
            td.cleanup()

    def test_cu_source_disables_candidate(self):
        td, root = self.make_tree("__global__ void k() {}\n", suffix=".cu")
        try:
            out = self.run_audit(root)
            self.assertFalse(out["cpu_only_rebuild_candidate"])
            self.assertTrue(out["cuda_source_files"])
        finally:
            td.cleanup()


if __name__ == "__main__":
    unittest.main()
