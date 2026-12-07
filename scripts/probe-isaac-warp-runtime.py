from __future__ import annotations

import sys


def main() -> None:
    import omni.warp.core  # noqa: F401 - verifies the exact extension module that failed in P6
    import warp as wp

    version = str(getattr(wp, "__version__", "<unknown>"))
    module_path = str(getattr(wp, "__file__", "<none>"))

    print(f"ISAAC_WARP_PYTHON={sys.executable}")
    print(f"ISAAC_WARP_MODULE={module_path}")
    print(f"ISAAC_WARP_VERSION={version}")

    assert version.startswith("1.12."), f"unexpected Warp version: {version}"
    assert hasattr(wp, "int32"), "warp.int32 missing"
    assert hasattr(wp, "array"), "warp.array missing"
    assert hasattr(wp, "kernel"), "warp.kernel missing"

    print("ISAAC_WARP_TOPLEVEL=PASS")
    print("ISAAC_WARP_PREFLIGHT=PASS")

    import omni.kit.app

    omni.kit.app.get_app().post_quit(0)


main()
