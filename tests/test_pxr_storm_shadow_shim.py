from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_storm_shadow_shim_builds_and_exports_expected_openusd_symbols(tmp_path: Path) -> None:
    out_dir = tmp_path / "storm-shadow-shim"
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "ISAAC_RADEON_STORM_SHADOW_SHIM_DIR": str(out_dir)}
    res = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ensure-pxr-storm-shadow-shim.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    so_path = Path(res.stdout.strip())
    assert so_path.is_file()

    nm = subprocess.run(
        ["nm", "-D", "--defined-only", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    expected = [
        "_ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController15SetRenderParamsERKNS_19HdxRenderTaskParamsE",
        "_ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController16SetLightingStateERKNS_9TfWeakPtrINS_24GlfSimpleLightingContextEEE",
        "_ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController13SetCollectionERKNS_17HdRprimCollectionE",
        "_ZN35pxrInternal_v0_25_11__pxrReserved__18UsdImagingDelegate18GetLightParamValueERKNS_7SdfPathERKNS_7TfTokenE",
        "_ZN35pxrInternal_v0_25_11__pxrReserved__18UsdImagingDelegate9GetExtentERKNS_7SdfPathE",
        "_ZNK35pxrInternal_v0_25_11__pxrReserved__9HdStLight3GetERKNS_7TfTokenE",
        "_ZN35pxrInternal_v0_25_11__pxrReserved__24GlfSimpleLightingContext9SetLightsERKSt6vectorINS_14GlfSimpleLightESaIS2_EE",
        "isaac_radeon_fit_scene_bounds",
        "isaac_radeon_compute_shadow_matrix",
        "glFlush",
    ]
    for sym in expected:
        assert sym in nm, f"missing exported OpenUSD bridge symbol: {sym}"

    src = (ROOT / "compat" / "pxr-storm-shadow-shim.cpp").read_text(encoding="utf-8")
    assert "__glewSemaphoreParameterui64vEXT" in src
    assert "glGetSemaphoreParameterivNV" in src
    assert "0x9595u" in src
    assert "0x95B5u" in src


def test_storm_shadow_shim_bbox_autofit_and_multilight_matrices(tmp_path: Path) -> None:
    import ctypes

    out_dir = tmp_path / "storm-shadow-shim-math"
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "ISAAC_RADEON_STORM_SHADOW_SHIM_DIR": str(out_dir)}
    res = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ensure-pxr-storm-shadow-shim.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(res.stdout.strip())
    lib.isaac_radeon_fit_scene_bounds.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.isaac_radeon_compute_shadow_matrix.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]

    # 1. Scene BBox auto-fit ignores a huge 60x60x0.02 ground plane and fits the 3D robot/props at (4, 2, 1).
    aabbs = (ctypes.c_double * 18)(
        -30.0, -30.0, -0.01, 30.0, 30.0, 0.01,  # large flat ground plane
        3.0, 1.0, 0.0, 5.0, 3.0, 2.0,           # 3D subject centered at (4, 2, 1)
        3.5, 1.5, 0.2, 4.5, 2.5, 1.8,           # second 3D prop inside same region
    )
    center = (ctypes.c_double * 3)()
    radius = ctypes.c_double()
    valid = ctypes.c_int()
    lib.isaac_radeon_fit_scene_bounds(aabbs, 3, center, ctypes.byref(radius), ctypes.byref(valid))
    assert valid.value == 1
    assert abs(center[0] - 4.0) < 1e-6
    assert abs(center[1] - 2.0) < 1e-6
    assert abs(center[2] - 1.0) < 1e-6
    assert 1.5 < radius.value < 2.0  # sqrt(1^2 + 1^2 + 1^2) = 1.732, not 42m ground plane!

    def project(mat16, pt):
        x, y, z = pt
        cx = x * mat16[0] + y * mat16[4] + z * mat16[8] + mat16[12]
        cy = x * mat16[1] + y * mat16[5] + z * mat16[9] + mat16[13]
        cz = x * mat16[2] + y * mat16[6] + z * mat16[10] + mat16[14]
        cw = x * mat16[3] + y * mat16[7] + z * mat16[11] + mat16[15]
        return (cx / cw, cy / cw, cz / cw, cw)

    mat = (ctypes.c_double * 16)()

    # 2. Directional DistantLight (w=0) auto-centers on shifted scene center (4, 2, 1).
    lp_dir = (ctypes.c_float * 4)(0.5, -0.4, 0.8, 0.0)
    sd_def = (ctypes.c_float * 3)(0.0, 0.0, -1.0)
    lib.isaac_radeon_compute_shadow_matrix(lp_dir, sd_def, 180.0, center, radius.value, 1, 2048, mat)
    nx, ny, nz, nw = project(mat, (4.0, 2.0, 1.0))
    assert abs(nw - 1.0) < 1e-6
    assert abs(nx) < 0.02 and abs(ny) < 0.02
    assert -0.2 < nz < 0.2

    # 3. Positional SphereLight (w=1) aims perspective frustum from (8, 6, 7) at scene center (4, 2, 1).
    lp_pos = (ctypes.c_float * 4)(8.0, 6.0, 7.0, 1.0)
    lib.isaac_radeon_compute_shadow_matrix(lp_pos, sd_def, 180.0, center, radius.value, 1, 2048, mat)
    nx, ny, nz, nw = project(mat, (4.0, 2.0, 1.0))
    assert nw > 1.0  # true perspective projection (w = -z_view > 0)
    assert abs(nx) < 1e-4 and abs(ny) < 1e-4
    assert -1.0 < nz < 1.0

    # 4. Focused SpotLight (w=1, cutoff=25 deg) aims along spot_dir=(0, 0, -1).
    lp_spot = (ctypes.c_float * 4)(1.0, -2.0, 6.0, 1.0)
    sd_down = (ctypes.c_float * 3)(0.0, 0.0, -1.0)
    lib.isaac_radeon_compute_shadow_matrix(lp_spot, sd_down, 25.0, center, radius.value, 1, 2048, mat)
    nx, ny, nz, nw = project(mat, (1.0, -2.0, 1.0))
    assert nw > 1.0
    assert abs(nx) < 1e-4 and abs(ny) < 1e-4
    assert -1.0 < nz < 1.0

    # 5. Directional area emitter (RectLight/DiskLight, w=1, cutoff=90 deg) honors emitter normal
    #    while keeping the scene center (4, 2, 1) cleanly inside the perspective NDC frustum.
    lp_rect = (ctypes.c_float * 4)(4.0, 2.0, 6.5, 1.0)
    lib.isaac_radeon_compute_shadow_matrix(lp_rect, sd_down, 90.0, center, radius.value, 1, 2048, mat)
    nx, ny, nz, nw = project(mat, (4.0, 2.0, 1.0))
    assert nw > 1.0
    assert abs(nx) < 1e-3 and abs(ny) < 1e-3
    assert -1.0 < nz < 1.0


def test_visual_fidelity_png_and_diff_helpers(tmp_path: Path) -> None:
    import importlib.util
    import types
    import sys

    # Stub Kit/USD imports so we can unit-test the pure-Python PNG & metric helpers offline.
    stub_names = [
        "carb",
        "omni",
        "omni.kit",
        "omni.kit.app",
        "omni.kit.viewport",
        "omni.kit.viewport.utility",
        "omni.usd",
        "pxr",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}
    try:
        for name in stub_names:
            mod = types.ModuleType(name)
            if name == "omni.kit.viewport.utility":
                mod.capture_viewport_to_file = None
                mod.get_active_viewport = None
                mod.next_viewport_frame_async = None
            elif name == "pxr":
                mod.Gf = mod.Sdf = mod.UsdGeom = mod.UsdLux = mod.UsdShade = None
            sys.modules[name] = mod

        spec = importlib.util.spec_from_file_location(
            "probe_radeon_visual_fidelity_unit",
            ROOT / "scripts" / "probe-radeon-visual-fidelity.py",
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        tex = mod.generate_textures(tmp_path / "tex")
        for key in ("checker", "dome", "normal_flat", "normal_relief"):
            assert tex[key].is_file()

        # Synthetic shadow OFF vs ON pair
        p_off = tmp_path / "off.png"
        p_on = tmp_path / "on.png"
        mod.write_rgb_png(p_off, 32, 32, lambda x, y: (200, 200, 200))
        mod.write_rgb_png(p_on, 32, 32, lambda x, y: (80, 85, 95) if (8 <= x < 20 and 8 <= y < 20) else (200, 200, 200))
        diff = mod.analyze_shadow_diff(p_off, p_on)
        assert diff["darkened_pixels"] == 144
        assert diff["brightened_pixels"] == 0
        assert diff["darkened_fraction"] == 1.0
        assert diff["max_darkening"] >= 100
        assert diff["bbox"] == [8, 8, 19, 19]

        # Synthetic PBR color + normal-map pair
        p_flat = tmp_path / "flat.png"
        p_rel = tmp_path / "rel.png"
        mod.write_rgb_png(p_flat, 32, 32, lambda x, y: (140, 140, 140))

        def showcase_px(x: int, y: int):
            if x < 8 and y < 16:
                return (200, 40, 40)  # red
            if 8 <= x < 16 and y < 16:
                return (200, 160, 40)  # gold
            if 16 <= x < 24 and y < 16:
                return (40, 80, 200)  # blue
            if 24 <= x < 32 and y < 16:
                return (40, 180, 70)  # green
            return (190, 190, 190) if (x + y) % 2 == 0 else (90, 90, 90)

        mod.write_rgb_png(p_rel, 32, 32, showcase_px)
        cm = mod.analyze_color_and_normal(p_flat, p_rel)
        assert cm["pbr_red_pixels"] == 128
        assert cm["pbr_gold_pixels"] == 128
        assert cm["pbr_blue_pixels"] == 128
        assert cm["pbr_green_pixels"] == 128
        assert cm["normal_map_changed_pixels"] > 500
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
