import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

class ExtensionManifestAuditTests(unittest.TestCase):
    def test_non_optional_closure_and_optional_skip(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            isaac = Path(td)
            for name, version, deps in (
                ("a.core", "1.0.0", {"b.core": {}, "omni.rtx.optional": {"optional": True}}),
                ("b.core", "1.0.0", {"c.core": {}}),
                ("c.core", "1.0.0", {}),
            ):
                cfg = isaac / "exts" / f"{name}-{version}" / "config"
                cfg.mkdir(parents=True)
                dep_lines = "\n".join(
                    f'"{dep}" = ' + (
                        '{ optional = true }' if spec.get("optional") else '{}'
                    )
                    for dep, spec in deps.items()
                )
                (cfg / "extension.toml").write_text(
                    f'[package]\nversion = "{version}"\n\n[dependencies]\n{dep_lines}\n'
                )
            cp = subprocess.run(
                [
                    sys.executable,
                    str(root / "scripts/audit-extension-manifests.py"),
                    str(isaac),
                    "a.core",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            out = json.loads(cp.stdout)
            self.assertEqual(out["visited"], ["a.core", "b.core", "c.core"])
            self.assertNotIn("omni.rtx.optional", out["visited"])

if __name__ == "__main__":
    unittest.main()
