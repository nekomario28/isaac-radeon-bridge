# Contributing to `isaac-radeon-bridge`

Thank you for helping improve NVIDIA Isaac Sim and Isaac Lab support on AMD Radeon Linux!
Pull requests from external contributors (new GPU bring-up such as RDNA2 / RDNA3.5 / Strix Halo / RDNA4, bug fixes, tests, docs, and renderer/physics improvements) are very welcome.

---

## Core Engineering Principles

1. **Strict Backend Honesty (`UNKNOWN != FALSE`)**
   - Never fabricate or spoof unsupported NVIDIA-only APIs (OptiX, `omni.hydra.rtx`, DLSS, TensorRT, NVENC, CUDA VMM).
   - Always report the actual execution backend (`HdRadeonRendererPlugin`, `vulkan-radeon`, `AMD Radeon ... [ZLUDA]`, `cpu`, etc.) in structured logs and probe outputs.
2. **Clean-Room Apache-2.0 Licensing**
   - Do **not** copy NVIDIA proprietary source files, headers, or binaries into this repository.
   - Fetch third-party dependencies at bootstrap time into gitignored `_deps/`.
3. **No Machine-Specific Hardcoding**
   - Never hardcode user home paths or fixed PCI IDs (`1002:747e`); always use auto-detection (`scripts/common-env.sh` / `scripts/radeon-compat-env.sh`) with explicit environment overrides.
4. **Repository Hygiene**
   - Run Python with `PYTHONDONTWRITEBYTECODE=1` and never commit `__pycache__/`, `*.pyc`, `build/`, `results/`, or `PREBUILT_MANIFEST.txt`.
   - Keep `static-audit.sh` clean — CI rejects stray `.pyc`, `.log`, or untracked `.png` files outside `docs/assets/`.

---

## Fast Local Verification Before Opening a PR

### 1. Offline Gate (No GPU Required, ~15 s)
This runs the exact checks executed on GitHub-hosted CI for every pull request:

```bash
# All offline gates in one command (static-audit + pytest + zluda-patches + doctor-json)
./scripts/run-radeon-regression-suite.sh --offline

# Or run pytest / fatal ruff lint directly (configured via pyproject.toml)
PYTHONDONTWRITEBYTECODE=1 pytest
ruff check .
```

### 2. ROS 2 Rolling Colcon Check (Optional, Requires Docker)
```bash
bash scripts/verify-ros2-rolling-colcon-docker.sh
```

### 3. Live AMD Radeon Verification (Optional, When Testing on AMD Hardware)
```bash
# Environment & hardware summary (useful to paste in PR descriptions)
./isaac-sim.compatibility_check.sh --report

# Core hardware regression suite (quick) or full 17-gate suite
./scripts/run-radeon-regression-suite.sh --quick
./scripts/run-radeon-regression-suite.sh --full --json-summary /tmp/receipt.json

# Optional: record live CPU / GPU utilization & VRAM telemetry around any probe
python3 scripts/bench-telemetry.py -- ./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py
```

---

## How CI Works on Pull Requests

- **Automatic PR CI (`isaac-radeon-ci`, `ubuntu-latest`)**: Every pull request runs **Static Audit & Pytest** (bash syntax, workflow YAML validation, `ruff` fatal checks, `static-audit.sh`, full `pytest`, ZLUDA patch-series verification, and offline receipt guard) plus **ROS 2 Rolling Colcon & Pluginlib**.
  - For first-time external contributors, GitHub requires a one-click maintainer approval before the first workflow run starts.
- **Self-Hosted Hardware Workflows (`workflow_dispatch` only)**: The `p6-*` through `p22-*` and `ci-final-regression` workflows target the maintainer's self-hosted Radeon GPU machine and are **never auto-triggered on fork PRs** for security and fast contributor feedback. Maintainers run hardware gates manually after code review when needed.
- **Draft PRs**: Feel free to open a Draft PR early to share bring-up progress or discuss design trade-offs!

---

## Hardware Compatibility Reports

Have an **RDNA2 (RX 6000)**, **RDNA3 (RX 7000)**, **RDNA3.5 (Ryzen AI / Strix Point / Strix Halo)**, or **RDNA4 (RX 9060/9070 / AI PRO R9700)** system?
Run `./isaac-sim.compatibility_check.sh --report` and open a **Hardware Compatibility Report** issue so we can expand [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md).

---

## Versioning & PR Tips

- We follow [Semantic Versioning 2.0.0](https://semver.org/) tracked in [`VERSION`](VERSION) and [`CHANGELOG.md`](CHANGELOG.md).
- Routine PRs do **not** need to bump `VERSION`; maintainers cut `0.x.y` releases and rebuild prebuilt bundles/Docker images after merging.
- Keep PRs focused and include targeted unit tests under `tests/` whenever adding GPU/ROCm detection logic, environment hooks, or CLI flags.
