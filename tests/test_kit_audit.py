import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class KitAuditTests(unittest.TestCase):
    def test_audit_flags_nvidia_and_experimental(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.kit"
            p.write_text('''[package]\nname="x"\n[dependencies]\n"omni.hydra.pxr"={}\n"omni.hydra.rtx"={}\n"isaacsim.core.experimental.prims"={}\n''')
            cp = subprocess.run(
                [sys.executable, str(ROOT / "scripts/audit-kit-app.py"), str(p)],
                check=True, capture_output=True, text=True,
            )
            out=json.loads(cp.stdout)
            self.assertIn("omni.hydra.rtx", out["nvidia_direct_dependencies"])
            self.assertIn("isaacsim.core.experimental.prims", out["experimental_direct_dependencies"])

    def test_compare_dependency_diff(self):
        with tempfile.TemporaryDirectory() as td:
            a=Path(td)/"a.kit"; b=Path(td)/"b.kit"
            a.write_text('[dependencies]\n"omni.hydra.pxr"={}\n')
            b.write_text('[dependencies]\n"omni.hydra.pxr"={}\n"omni.hydra.rtx"={}\n')
            cp=subprocess.run(
                [sys.executable, str(ROOT / "scripts/compare-kit-profiles.py"), str(a), str(b)],
                check=True, capture_output=True, text=True,
            )
            out=json.loads(cp.stdout)
            self.assertEqual(out["added"], ["omni.hydra.rtx"])
            self.assertEqual(out["candidate_nvidia_direct"], ["omni.hydra.rtx"])

if __name__ == "__main__":
    unittest.main()
