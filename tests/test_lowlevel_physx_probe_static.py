import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "scripts/probe-lowlevel-physx.py"


class LowLevelPhysxProbeStaticTests(unittest.TestCase):
    def test_omni_physx_import_is_not_function_local(self):
        """Avoid Python making `omni` local to main via `import omni.physx`."""
        tree = ast.parse(PROBE.read_text(encoding="utf-8"))

        module_imports = [node for node in tree.body if isinstance(node, ast.Import)]
        self.assertTrue(
            any(alias.name == "omni.physx" for node in module_imports for alias in node.names)
        )

        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "main"
        )
        self.assertFalse(
            any(
                isinstance(node, ast.Import)
                and any(alias.name == "omni.physx" for alias in node.names)
                for node in ast.walk(main)
            )
        )


if __name__ == "__main__":
    unittest.main()
