import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/audit-runtime-extension-versions.py"


class RuntimeExtensionVersionTests(unittest.TestCase):
    def run_case(self, app_text, log_text):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            app=d/"app.kit"; log=d/"run.log"
            app.write_text(app_text); log.write_text(log_text)
            cp=subprocess.run([sys.executable,str(SCRIPT),str(app),str(log)],capture_output=True,text=True,check=True)
            return json.loads(cp.stdout)

    def test_exact_lock_matches(self):
        out=self.run_case(
            '[dependencies]\n"omni.foo"={version="=1.2.3"}\n',
            '[1.0s] [ext: omni.foo-1.2.3] startup\n',
        )
        self.assertTrue(out["direct_lock_verified"])

    def test_exact_lock_mismatch(self):
        out=self.run_case(
            '[dependencies]\n"omni.foo"={version="=1.2.3"}\n',
            '[1.0s] [ext: omni.foo-1.2.4] startup\n',
        )
        self.assertEqual(out["exact_lock_mismatches"],["omni.foo"])
        self.assertFalse(out["direct_lock_verified"])

    def test_missing_startup_is_failure(self):
        out=self.run_case('[dependencies]\n"omni.foo"={version="=1.2.3"}\n','')
        self.assertEqual(out["missing_startup_lines"],["omni.foo"])
        self.assertFalse(out["direct_lock_verified"])


if __name__ == "__main__":
    unittest.main()
