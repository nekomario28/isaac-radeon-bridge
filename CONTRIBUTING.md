# Contributing to `isaac-radeon-bridge`

Thank you for helping improve NVIDIA Isaac Sim compatibility on AMD Radeon Linux!

## Core Engineering Principles

1. **Strict Backend Honesty (`UNKNOWN != FALSE`)**:
   - Never fabricate or spoof NVIDIA RTX, DLSS, TensorRT, VPI, or OptiX capabilities.
   - Always report the actual execution backend (`radeon-storm-rayquery`, `vulkan-radeon`, `AMD Radeon ... [ZLUDA]`, `cpu`, etc.) in structured logs and probe outputs.
2. **Clean-Room Apache-2.0 Licensing**:
   - Do **not** copy NVIDIA proprietary source files, headers, or binaries into this repository.
   - Keep third-party dependencies fetched at bootstrap time into `_deps/` (gitignored).
3. **No Machine-Specific Hardcoding**:
   - Never hardcode user home paths or fixed PCI IDs (`1002:747e`); always use auto-detection (`scripts/common-env.sh` / `scripts/radeon-compat-env.sh`) with env overrides.
4. **Hygiene**:
   - Run Python with `PYTHONDONTWRITEBYTECODE=1` and never commit `__pycache__/`, `*.pyc`, `build/`, or `results/` artifacts.

## Local Verification Before Opening a PR

```bash
# 1. Unit tests (no GPU required)
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider tests/

# 2. Static & C++ contract audit (no GPU required)
PYTHONDONTWRITEBYTECODE=1 bash scripts/static-audit.sh

# 3. Upstream ZLUDA patch series consistency check (no GPU required)
./scripts/verify-zluda-upstream-patch-series.sh

# 4. ROS 2 Rolling Colcon + pluginlib check (if Docker is available)
bash scripts/verify-ros2-rolling-colcon-docker.sh

# 5. Live Radeon GPU verification (if on AMD Radeon Linux with Isaac Sim 6.0.1)
./scripts/probe-official-compat-suite.sh
./scripts/run-radeon-visual-fidelity.sh
./scripts/run-p22-two-process-ipc.sh
```

## Hardware Compatibility Reports

Have an **RDNA2 (RX 6000)**, **RDNA3 (RX 7000)**, **RDNA3.5 (Ryzen AI / Strix)**, or **RDNA4 (RX 9060/9070 / AI PRO R9700)** system?
Run `./isaac-sim.compatibility_check.sh` and open a **Hardware Compatibility Report** issue so we can expand [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md)!

## Versioning Policy

We follow [Semantic Versioning 2.0.0](https://semver.org/) tracked in [`VERSION`](VERSION) and [`CHANGELOG.md`](CHANGELOG.md):
- Routine PRs land on `main` without bumping `VERSION`.
- Maintainers cut `0.x.y` patch releases for bug-fix batches and `0.x.0` minor releases for major verified milestones.
