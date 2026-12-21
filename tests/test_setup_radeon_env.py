from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "setup-radeon-env.sh"


def test_setup_radeon_env_help_and_install_deps_dry_run() -> None:
    res = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True, check=True)
    assert "--doctor" in res.stdout
    assert "--install-deps" in res.stdout
    assert "--bootstrap" in res.stdout

    dry = subprocess.run(
        ["bash", str(SCRIPT), "--install-deps"], capture_output=True, text=True, check=True
    )
    assert "Dry-run only" in dry.stdout
    assert "Detected distro:" in dry.stdout


def test_setup_radeon_env_doctor_json_schema() -> None:
    res = subprocess.run(
        ["bash", str(SCRIPT), "--doctor", "--json"], capture_output=True, text=True, check=True
    )
    data = json.loads(res.stdout)
    for key in (
        "distro",
        "gpus",
        "kfd_present",
        "kfd_accessible",
        "rocm_hip_found",
        "mesa_radv_detected",
        "vk_khr_ray_query",
        "storm_shadow_shim_built",
        "cxx_compiler_found",
    ):
        assert key in data, f"missing doctor JSON key: {key}"
    assert isinstance(data["gpus"], list)
    assert "family" in data["distro"]


def test_amd_pci_id_classification_covers_rdna2_rdna3_rdna4() -> None:
    # Extract and invoke classify_amd_pci_id directly via bash function loading.
    code = f"""
    set -euo pipefail
    eval "$(sed -n '/^classify_amd_pci_id()/,/^}}/p' "{SCRIPT}")"
    classify_amd_pci_id 73df
    classify_amd_pci_id 747e
    classify_amd_pci_id 150e
    classify_amd_pci_id 1586
    classify_amd_pci_id 15bf
    classify_amd_pci_id 7550
    classify_amd_pci_id 7552
    classify_amd_pci_id 1114
    classify_amd_pci_id 13c0
    """
    res = subprocess.run(["bash", "-c", code], capture_output=True, text=True, check=True)
    lines = res.stdout.strip().splitlines()
    assert len(lines) == 9
    assert lines[0].startswith("RDNA2|gfx1031|")
    assert lines[1].startswith("RDNA3|gfx1101|")
    assert lines[2].startswith("RDNA3.5|gfx1150|")
    assert lines[3].startswith("RDNA3.5|gfx1151|")
    assert lines[4].startswith("RDNA3|gfx1103|")
    assert lines[5].startswith("RDNA4|gfx1201|")
    assert lines[6].startswith("RDNA4|gfx1201|")
    assert lines[7].startswith("RDNA3.5|gfx1152|")
    assert lines[8].startswith("RDNA2_IGPU|gfx1036|")
