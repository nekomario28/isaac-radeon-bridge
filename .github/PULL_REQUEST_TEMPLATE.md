## Summary

<!-- Briefly explain what this PR changes and why. Link any related issues (e.g., Fixes #123). -->

## Hardware & Environment (if tested on AMD Radeon hardware)

<!-- Leave as N/A for docs / offline / CI-only changes. -->
- **GPU & Arch**: <!-- e.g., Radeon RX 7800 XT (RDNA3 / gfx1101) or Radeon 8060S (RDNA3.5 / gfx1151) -->
- **Distro & Kernel**: <!-- e.g., Ubuntu 24.04 / CachyOS, Linux 6.14 -->
- **Mesa RADV / ROCm**: <!-- e.g., Mesa 26.x, ROCm 6.4 / 7.x / 10.x -->
- **Isaac Sim / Isaac Lab Version**: <!-- e.g., Isaac Sim 6.2.0, Isaac Lab v3.1.0 -->

## Verification

<!-- Check all that apply and paste key structured PASS markers / metrics when relevant. -->
- [ ] Offline CI suite passed locally: `./scripts/run-radeon-regression-suite.sh --offline`
- [ ] Python fatal lint check passed: `ruff check .` (or verified no syntax/undefined-name errors)
- [ ] Live AMD Radeon verification run (specify tier: **T1 Kernel** / **T2 Subsystem** / **T3 App E2E**, plus command & key metrics if applicable)
- [ ] Unit tests added or updated for new behavior

## Policy Checklist

- [ ] **Honest backend reporting**: No spoofing of unsupported NVIDIA-only APIs (OptiX, `omni.hydra.rtx`, DLSS, TensorRT, NVENC).
- [ ] **Clean-room Apache-2.0**: No NVIDIA proprietary binaries, headers, or copyrighted source files included.
- [ ] **Portable & clean**: No machine-specific paths or hardcoded PCI IDs; no `__pycache__/`, `*.pyc`, `build/`, or `results/` artifacts committed.
