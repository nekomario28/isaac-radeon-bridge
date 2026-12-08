"""Comprehensive unit tests for RDNA2 / RDNA3 / RDNA3.5 / RDNA4 GPU auto-selection and ROCm overrides."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import pytest


REPO = Path(__file__).resolve().parents[1]


def _run_selector(tmp_path: Path, lspci_output: str, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir(exist_ok=True)
    lspci_exe = fake_bin / "lspci"
    lspci_exe.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"${FAKE_LSPCI_OUTPUT:-}\"\n", encoding="utf-8")
    lspci_exe.chmod(0o755)

    env = {
        "PATH": f"{fake_bin}:/usr/local/bin:/usr/bin:/bin",
        "FAKE_LSPCI_OUTPUT": lspci_output,
    }
    if extra_env:
        env.update(extra_env)

    script = (
        "set -euo pipefail\n"
        f"source {str(REPO / 'scripts/common-env.sh')!r}\n"
        "isaac_radeon_select_vulkan_device >/dev/null\n"
        "isaac_radeon_apply_rocm_arch_overrides >/dev/null\n"
        "printf 'MESA=%s\\n' \"${MESA_VK_DEVICE_SELECT:-}\"\n"
        "printf 'HSA=%s\\n' \"${HSA_OVERRIDE_GFX_VERSION:-}\"\n"
    )
    res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
    out: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


@pytest.mark.parametrize(
    ("name", "lspci_line", "expected_mesa", "expected_hsa"),
    [
        (
            "RDNA4_AI_PRO_R9700_32GB_gfx1201",
            "03:00.0 VGA compatible controller [0300]: AMD Radeon AI PRO R9700 [1002:7551]",
            "1002:7551!",
            "",
        ),
        (
            "RDNA4_RX_9070_XT_gfx1201",
            "03:00.0 VGA compatible controller [0300]: AMD Navi 48 [1002:7550]",
            "1002:7550!",
            "",
        ),
        (
            "RDNA4_RX_9060_XT_gfx1200",
            "03:00.0 VGA compatible controller [0300]: AMD Navi 44 [1002:7590]",
            "1002:7590!",
            "",
        ),
        (
            "RDNA3_RX_7900_XTX_gfx1100",
            "03:00.0 VGA compatible controller [0300]: AMD Navi 31 [1002:744c]",
            "1002:744c!",
            "",
        ),
        (
            "RDNA3_RX_7800_XT_gfx1101",
            "03:00.0 VGA compatible controller [0300]: AMD Navi 32 [1002:747e]",
            "1002:747e!",
            "",
        ),
        (
            "RDNA3_RX_7600_gfx1102",
            "03:00.0 VGA compatible controller [0300]: AMD Navi 33 [1002:7480]",
            "1002:7480!",
            "",
        ),
        (
            "RDNA2_RX_6800_XT_gfx1030",
            "03:00.0 VGA compatible controller [0300]: AMD Navi 21 [1002:73bf]",
            "1002:73bf!",
            "",
        ),
        (
            "RDNA2_RX_6700_XT_gfx1031_auto_override",
            "03:00.0 VGA compatible controller [0300]: AMD Navi 22 [1002:73df]",
            "1002:73df!",
            "10.3.0",
        ),
        (
            "RDNA2_RX_6600_XT_gfx1032_auto_override",
            "03:00.0 VGA compatible controller [0300]: AMD Navi 23 [1002:73ff]",
            "1002:73ff!",
            "10.3.0",
        ),
        (
            "RDNA35_Strix_Halo_8060S_gfx1151",
            "c4:00.0 Display controller [0380]: AMD Strix Halo [1002:1586]",
            "1002:1586!",
            "",
        ),
        (
            "RDNA35_Strix_Point_890M_gfx1150",
            "c4:00.0 VGA compatible controller [0300]: AMD Strix [1002:150e]",
            "1002:150e!",
            "",
        ),
        (
            "RDNA3_Phoenix_780M_gfx1103_auto_override",
            "c4:00.0 VGA compatible controller [0300]: AMD Phoenix1 [1002:15bf]",
            "1002:15bf!",
            "11.0.0",
        ),
    ],
)
def test_rdna_generation_auto_selection_and_hsa_overrides(
    tmp_path: Path, name: str, lspci_line: str, expected_mesa: str, expected_hsa: str
) -> None:
    del name
    got = _run_selector(tmp_path, lspci_line)
    assert got["MESA"] == expected_mesa
    assert got["HSA"] == expected_hsa


def test_discrete_radeon_prioritized_over_ryzen_igpu_regardless_of_pci_order(tmp_path: Path) -> None:
    # Ryzen iGPU appears FIRST in lspci, discrete RX 9070 XT appears SECOND.
    lspci_multi = "\n".join(
        [
            "01:00.0 VGA compatible controller [0300]: AMD Raphael iGPU [1002:13c0]",
            "03:00.0 VGA compatible controller [0300]: AMD Navi 48 [1002:7550]",
            "03:00.1 Audio device [0403]: AMD Audio [1002:ab30]",
        ]
    )
    got = _run_selector(tmp_path, lspci_multi)
    assert got["MESA"] == "1002:7550!"
    assert got["HSA"] == ""


def test_explicit_user_overrides_are_never_clobbered(tmp_path: Path) -> None:
    lspci_rx6700 = "03:00.0 VGA compatible controller [0300]: AMD Navi 22 [1002:73df]"

    # Explicit HSA_OVERRIDE_GFX_VERSION preserved
    got1 = _run_selector(tmp_path, lspci_rx6700, {"HSA_OVERRIDE_GFX_VERSION": "10.3.1"})
    assert got1["MESA"] == "1002:73df!"
    assert got1["HSA"] == "10.3.1"

    # Opt-out flag suppresses auto override
    got2 = _run_selector(tmp_path, lspci_rx6700, {"ISAAC_RADEON_NO_AUTO_HSA_OVERRIDE": "1"})
    assert got2["MESA"] == "1002:73df!"
    assert got2["HSA"] == ""

    # Explicit ISAAC_RADEON_VK_DEVICE overrides PCI detection
    got3 = _run_selector(tmp_path, lspci_rx6700, {"ISAAC_RADEON_VK_DEVICE": "1002:744c"})
    assert got3["MESA"] == "1002:744c!"
    assert got3["HSA"] == ""
