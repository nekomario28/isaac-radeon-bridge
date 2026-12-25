# Installation, GPU Matrix & Troubleshooting

This guide covers setting up `isaac-radeon-bridge` across Linux distributions (**Ubuntu / Debian**, **Fedora**, **Arch / CachyOS**) and AMD GPU generations (**RDNA2 / RDNA3 / RDNA3.5 / RDNA4**).

---

## 1. Quick Start (One-Command Setup)

1. Install **NVIDIA Isaac Sim 6.2.0** using any official method:
   - **Standalone archive (recommended):** extract to `~/isaacsim` (or pass `--isaac-root /path/to/isaacsim`),
   - **Python pip (Python 3.12 venv):** `pip install "isaacsim[all,extscache]==6.2.0.*" --extra-index-url https://pypi.nvidia.com`, or
   - **Docker:** skip host setup and use `./scripts/docker-isaac.sh` (see Section 4).

2. Run the one-command installer:
```bash
git clone https://github.com/nekomario28/isaac-radeon-bridge.git
cd isaac-radeon-bridge
./install.sh
```

`./install.sh` automatically:
- Checks your AMD GPU, Mesa RADV (`VK_KHR_ray_query`), ROCm/HIP, `/dev/kfd`, and `ISAAC_ROOT`.
- Downloads the SHA-256-verified prebuilt bundle (~10 s on Arch/CachyOS ROCm 7 and Ubuntu 24.04 ROCm 6.4 — requiring only `curl`, `tar`, and `vulkaninfo`, with no compilers needed) or installs missing host build packages and builds locally from source (patched ZLUDA, RADV UUID shim, Hydra Storm shadow bridge, P17 Vulkan Ray-Query sensors, and `HdRadeonPathTracer`; pass `--skip-deps` to skip package checks, `--yes` for non-interactive).
- Exposes `isaacsim`, `isaac-sim`, `isaac-sim.newton.sh`, and `isaac-python` in `~/.local/bin` and wires reversible drop-in symlinks inside `$ISAAC_ROOT` (originals are backed up as `*.nvidia-orig`).

3. Launch using the **exact official NVIDIA Isaac Sim commands**:
```bash
cd ~/isaacsim
./isaac-sim.sh                                                   # Full GUI Editor (Radeon Path Tracer ON; --storm for raster)
./python.sh standalone_examples/api/isaacsim.core.experimental.api/add_cubes.py
./isaac-sim.newton.sh                                            # Full GUI Editor with Newton GPU Physics
source setup_python_env.sh                                       # Enable plain `python my_script.py` in this shell

# Or from any directory:
isaacsim
isaac-python path/to/your_script.py
```

Restore untouched NVIDIA scripts at any time:
```bash
./install.sh --uninstall
```

> **Advanced / manual control:** `./scripts/setup-radeon-env.sh --doctor`, `--install-deps`, and `--bootstrap [--with-pathtracer]` remain available if you prefer running each step individually. Set `ISAAC_RADEON_NO_PREBUILT=1` to force a full source build instead of fetching prebuilt binaries.

---

## 2. AMD GPU Architecture Matrix (RDNA2 / RDNA3 / RDNA3.5 / RDNA4)

| Architecture | Example GPUs | LLVM Target | Vulkan RADV + Path Tracer + Storm Shadows | ROCm / HIP / ZLUDA Notes |
| --- | --- | --- | --- | --- |
| **RDNA2** (Navi 21) | RX 6800 / 6800 XT / 6900 XT / 6950 XT | `gfx1030` | Supported (Mesa >= 24.0) | ROCm native `gfx1030` |
| **RDNA2** (Navi 22 / 23) | RX 6700 XT / 6750 XT / 6600 / 6650 XT | `gfx1031` / `gfx1032` | Supported (Mesa >= 24.0) | Auto-handled by `common-env.sh` (`HSA_OVERRIDE_GFX_VERSION=10.3.0`) |
| **RDNA3** (Navi 31 / 32 / 33) | RX 7900 XTX / **RX 7800 XT (verified)** / RX 7700 XT / RX 7600 | `gfx1100` / `gfx1101` / `gfx1102` | **Hardware-verified** (`VK_KHR_ray_query` + `VK_KHR_cooperative_matrix`, Path Tracer v8.1, Storm shadows) | ROCm 6.2–7.x / 10.x native (`gfx1101` verified on RX 7800 XT) |
| **RDNA3.5** (APU) | Radeon 780M / 890M / **8060S (Strix Halo, verified)** | `gfx1103` / `gfx1150` / `gfx1151` | **Hardware-verified** on 8060S (Mesa >= 24.2) | Unified memory; `gfx115x` auto-selects ROCm 7.2 / 10.x torch & `MIOPEN_FIND_MODE=FAST`; `gfx1103` auto-sets `HSA_OVERRIDE_GFX_VERSION=11.0.0` |
| **RDNA4** (Navi 48 / 44) | Radeon AI PRO R9700 / RX 9070 / RX 9060 | `gfx1201` / `gfx1200` | Supported (Mesa >= 25.0 + Linux >= 6.12) | Requires ROCm >= 6.4 / 7.x for `gfx1200`/`gfx1201` HIP/ZLUDA |

> Note: Hardware verification receipts in this repository are measured on **AMD Radeon RX 7800 XT (`1002:747e`, RDNA3 `gfx1101`)** and **AMD Radeon 8060S (`1002:1586`, RDNA3.5 `gfx1151`)**. See [`HARDWARE_COMPATIBILITY_MATRIX.md`](HARDWARE_COMPATIBILITY_MATRIX.md) for verified host receipts and how to submit a community GPU report.

---

## 3. Distro-Specific Package Setup

### Ubuntu 22.04 / 24.04 (and Debian / Pop!_OS)

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config git git-lfs curl \
  python3 python3-venv python3-pip glslang-tools \
  mesa-vulkan-drivers vulkan-tools libvulkan-dev liblz4-dev
```

- **ROCm HIP (for GPU-PhysX / Warp / Newton / Isaac Lab):** Install `hip-runtime-amd` from [ROCm Linux installation docs](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/). Prebuilt bundles match **Ubuntu 24.04 + ROCm 6.4** (`libamdhip64.so.6`); on ROCm 7.x Ubuntu hosts, install Rust (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y`) for automatic local ZLUDA build.
- **Device permissions:**
  ```bash
  sudo usermod -aG video,render "$USER"
  # Log out and back in (or run: newgrp render)
  ```

### Fedora 40 / 41 / 42

```bash
sudo dnf install -y \
  gcc gcc-c++ cmake ninja-build pkgconf-pkg-config git git-lfs curl \
  python3 python3-pip glslang \
  mesa-vulkan-drivers vulkan-tools vulkan-loader-devel lz4-devel
```

- **ROCm:** `sudo dnf install -y rocm-hip rocminfo` (or use AMD's upstream ROCm repo).
- **SELinux:** If Kit fails to `LD_PRELOAD` locally compiled shims under strict SELinux policies, run `restorecon -Rv build/`.

### Arch Linux / CachyOS / EndeavourOS

```bash
sudo pacman -S --needed \
  base-devel cmake ninja pkgconf git git-lfs curl \
  python glslang vulkan-radeon vulkan-tools vulkan-headers lz4 openimagedenoise
```

- **ROCm:** `sudo pacman -S --needed rocm-hip-runtime rocminfo` (or `rocm-hip-sdk`). Prebuilt bundles (`arch-rocm7`) include `HdRadeonPathTracer`, patched ZLUDA, and all native shims out of the box.
- **Intel OIDN AI Denoiser:** Installing `openimagedenoise` enables automatic OIDN 2.x denoising in `HdRadeonPathTracer` (with automatic startup self-test and AVX-512 CPU fallback if ROCm HIP OIDN fails).
- See [`CACHYOS_COMPAT.md`](CACHYOS_COMPAT.md) for rolling-distro library notes (`libxcrypt-compat`, Python 3.12 bundled in Kit vs host Python).

---

## 4. Docker-Only Setup (No Host ROCm / Vulkan Needed)

```bash
docker pull ghcr.io/nekomario28/isaac-radeon-bridge:latest

# Launch GUI Editor or standalone Python scripts with one command:
./scripts/docker-isaac.sh isaac-sim.sh
./scripts/docker-isaac.sh isaac-python /isaac-sim/standalone_examples/api/isaacsim.ros2.bridge/clock.py --headless
./scripts/docker-isaac.sh                                        # Interactive shell
```

`./scripts/docker-isaac.sh` forwards `/dev/dri`, `/dev/kfd`, persistent Kit & ZLUDA shader caches, `$PWD -> /workspace`, and X11 `DISPLAY` automatically. For multi-service workflows, see [`docker/compose.yml`](../docker/compose.yml).

---

## 5. Renderer Selection & Hydra Storm Shadow Tuning

- **Default renderer:** When `HdRadeonPathTracer` is built, `./isaac-sim.sh` and `./python.sh` enable `HdRadeonRendererPlugin` automatically. Pass `--storm` (or `ISAAC_RADEON_PATHTRACER=0`) to use OpenUSD Hydra Storm rasterization.
- **Hydra Storm shadow bridge** ([`compat/pxr-storm-shadow-shim.cpp`](../compat/pxr-storm-shadow-shim.cpp)) supports live scene BBox auto-fit, multi-light shadows (`DistantLight`, `SphereLight`, `RectLight`, `DiskLight`, `SpotLight`), and soft PCF filtering:

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `ISAAC_RADEON_PATHTRACER` | auto (`1` if built) | Set to `0` to default to Hydra Storm rasterizer, `1` for Radeon Path Tracer (`v8.1`) |
| `ISAAC_RADEON_PT_DENOISER` | `auto` | Path Tracer denoiser: `neural` / `neural-wmma` (RDNA3/4 FP16 WMMA), `neural-alu` (RDNA2), `atrous`, `oidn`, `off` |
| `ISAAC_RADEON_PT_UPSCALER` | `taau` | Path Tracer upscaler/AA: `taau` (Motion-Vector TAAU / Halton DLAA) or `spatial` (Catmull-Rom + RCAS) |
| `ISAAC_RADEON_PT_WAVEFRONT` | `0` | Set to `1` to enable 6-stage Wavefront Path Tracing + 16-bucket Material/Direction SER sorting |
| `ISAAC_RADEON_PT_RADIANCE_CACHE` | `auto` | World-Space SHaRC Radiance Hash-Grid Cache: `auto`, `on`, or `off` |
| `ISAAC_RADEON_DISABLE_STORM_SHADOWS` | `0` | Set to `1` to disable the Storm shadow bridge |
| `ISAAC_RADEON_STORM_SHADOW_QUALITY` | `high` | Preset: `low` (1024), `medium` (2048), `high` (2048), `ultra` (4096) |
| `ISAAC_RADEON_STORM_SHADOW_AUTO_FIT` | `1` | Set to `0` to disable live scene BBox auto-fit |
| `ISAAC_RADEON_STORM_SHADOW_RES` | preset | Explicit shadow-map resolution override (e.g. `4096`) |
| `ISAAC_RADEON_STORM_SHADOW_BIAS` | auto | Explicit depth bias override (e.g. `-0.0008`) |
| `ISAAC_RADEON_STORM_SHADOW_BLUR` | auto | Explicit PCF filter width in meters (e.g. `0.015`) |

---

## 6. Troubleshooting

### Desktop has both Ryzen iGPU and discrete Radeon dGPU
`radeon-compat-env.sh` automatically pins your discrete Radeon GPU via `MESA_VK_DEVICE_SELECT` and defaults `SimulationApp` to single-GPU mode (`multi_gpu=False`) so secondary Ryzen iGPU (`device 1`) `CUDA error 101` noise is eliminated.
- Override discrete GPU selection: `export ISAAC_RADEON_VK_DEVICE=1002:XXXX` (check IDs with `vulkaninfo --summary`).
- Opt into multi-GPU on genuine multi-dGPU workstations: `export ISAAC_RADEON_ALLOW_MULTI_GPU=1`.

### `/dev/kfd` permission denied or HIP finds 0 devices
```bash
ls -l /dev/kfd /dev/dri/renderD*
sudo usermod -aG video,render "$USER"
```
Log out and back in, then verify with `./isaac-sim.compatibility_check.sh`.

### Custom Isaac Sim directory not detected
Run `./install.sh --isaac-root /path/to/isaacsim` once (saved to `~/.config/isaac-radeon-bridge/isaac_root`), or export `ISAAC_ROOT=/path/to/isaacsim`.

### Stale ZLUDA PTX compilation cache after upgrading ZLUDA or ROCm
```bash
rm -rf ~/.cache/zluda
```

### Headless runs hang waiting for a GUI dialog (`zenity`)
On headless terminals or CI, pass `--headless` / `--no-window` or put `scripts/zenity-noninteractive.sh` earlier in `PATH`.
