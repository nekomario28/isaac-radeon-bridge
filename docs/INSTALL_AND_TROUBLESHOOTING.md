# Installation, GPU Matrix & Troubleshooting

This guide covers setting up `isaac-radeon-bridge` across Linux distributions (**Ubuntu / Debian**, **Fedora**, **Arch / CachyOS**) and AMD GPU generations (**RDNA2 / RDNA3 / RDNA3.5 / RDNA4**).

---

## 1. Quick Start (One-Command Doctor & Bootstrap)

```bash
git clone https://github.com/nekomario28/isaac-radeon-bridge.git
cd isaac-radeon-bridge

# 1. Inspect GPU architecture, Mesa RADV, ROCm/HIP, /dev/kfd, and Isaac Sim path
./scripts/setup-radeon-env.sh --doctor

# 2. Preview (or install with --yes) distro-specific dependencies
./scripts/setup-radeon-env.sh --install-deps
./scripts/setup-radeon-env.sh --install-deps --yes

# 3. Build native shims (Hydra Storm shadow bridge + ZLUDA RADV UUID shim)
./scripts/setup-radeon-env.sh --bootstrap

# 4. Launch Isaac Sim 6.0.1
ISAAC_ROOT=/path/to/isaacsim ./scripts/run-isaac-radeon.sh
```

For GPU physics / cloth / fluid / parallel RL via Newton 1.2.1 + Warp on Radeon, also install ROCm HIP and run:

```bash
./scripts/bootstrap-zluda.sh
./scripts/ensure-zluda-physx-sm-selection.sh
```

---

## 2. AMD GPU Architecture Matrix (RDNA2 / RDNA3 / RDNA3.5 / RDNA4)

| Architecture | Example GPUs | LLVM Target | Vulkan RADV + Storm Shadows + Ray Query | ROCm / HIP / ZLUDA Notes |
| --- | --- | --- | --- | --- |
| **RDNA2** (Navi 21) | RX 6800 / 6800 XT / 6900 XT / 6950 XT | `gfx1030` | Supported (Mesa >= 24.0) | ROCm native `gfx1030` |
| **RDNA2** (Navi 22 / 23) | RX 6700 XT / 6750 XT / 6600 / 6650 XT | `gfx1031` / `gfx1032` | Supported (Mesa >= 24.0) | Set `export HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| **RDNA3** (Navi 31 / 32 / 33) | RX 7900 XTX / **RX 7800 XT (verified)** / RX 7700 XT / RX 7600 | `gfx1100` / `gfx1101` / `gfx1102` | **Hardware-verified** (`VK_KHR_ray_query`, Storm 2048px/4096px shadows) | ROCm 6.2–7.2 native (`gfx1101` verified on RX 7800 XT) |
| **RDNA3.5** (APU) | Radeon 780M / 880M / 890M | `gfx1103` / `gfx1150` | Supported (Mesa >= 24.2) | Try `export HSA_OVERRIDE_GFX_VERSION=11.0.0` if HIP device is skipped |
| **RDNA4** (Navi 48) | RX 9070 / RX 9070 XT | `gfx1201` | Supported (Mesa >= 25.0 + Linux >= 6.12) | Requires ROCm >= 6.4 / 7.x for `gfx1201` HIP/ZLUDA |

> Note: Hardware verification receipts in this repository are measured on **AMD Radeon RX 7800 XT (`1002:747e`, RDNA3 `gfx1101`)**. Other RDNA2/3/3.5/4 SKUs use the same Mesa RADV + OpenUSD Storm + ROCm/ZLUDA stack and may require the `HSA_OVERRIDE_GFX_VERSION` or newer Mesa/kernel versions listed above.

---

## 3. Distro-Specific Package Setup

### Ubuntu 22.04 / 24.04 (and Debian / Pop!_OS)

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config git git-lfs curl \
  python3 python3-venv python3-pip \
  mesa-vulkan-drivers vulkan-tools libvulkan-dev liblz4-dev
```

- **ROCm**: Install official `rocm-hip-runtime` from [ROCm Linux installation docs](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/).
- **Device permissions**:
  ```bash
  sudo usermod -aG video,render "$USER"
  # Log out and back in (or run: newgrp render)
  ```

### Fedora 40 / 41 / 42

```bash
sudo dnf install -y \
  gcc gcc-c++ cmake ninja-build pkgconf-pkg-config git git-lfs curl \
  python3 python3-pip \
  mesa-vulkan-drivers vulkan-tools vulkan-loader-devel lz4-devel
```

- **ROCm**: Fedora provides `rocm-hip` / `rocm-opencl` / `rocminfo` in standard repos (`sudo dnf install rocm-hip rocminfo`), or use AMD's upstream ROCm repository for ROCm 7.x.
- **SELinux**: If Kit fails to `LD_PRELOAD` locally compiled shims under strict SELinux policies, verify file contexts with `restorecon -Rv build/`.

### Arch Linux / CachyOS / EndeavourOS

```bash
sudo pacman -S --needed \
  base-devel cmake ninja pkgconf git git-lfs curl \
  python vulkan-radeon vulkan-tools vulkan-headers lz4
```

- **ROCm**: `sudo pacman -S --needed rocm-hip-sdk rocminfo` (or `rocm-hip-runtime`).
- See [docs/CACHYOS_COMPAT.md](CACHYOS_COMPAT.md) for rolling-distro library notes (`libxcrypt-compat`, Python 3.12 bundled in Kit vs host Python).

---

## 4. Hydra Storm Shadow Bridge Tuning

The native OpenUSD 25.11 shadow-map bridge ([compat/pxr-storm-shadow-shim.cpp](../compat/pxr-storm-shadow-shim.cpp)) is enabled by default in `scripts/run-isaac-radeon.sh` and supports:

- **Live Scene BBox Auto-Fit**: Automatically tracks 3D shadow-casting prims (filtering out large flat ground planes) and snaps the orthographic shadow frustum to shadow-map texels so shadows stay crisp even on shifted or moving scenes.
- **Multi-Light Shadows**: Supports directional (`DistantLight`) and positional (`SphereLight`, `RectLight`, `DiskLight`, SpotLight) shadow-casting lights simultaneously.
- **Soft PCF + Depth-Scaled Bias**: Automatically scales OpenUSD's `PCF.ShadowFilterFragmentOnly` blur and depth bias to the scene extent and shadow map resolution.

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `ISAAC_RADEON_DISABLE_STORM_SHADOWS` | `0` | Set to `1` to disable the shadow bridge |
| `ISAAC_RADEON_STORM_SHADOW_QUALITY` | `high` | Preset: `low` (1024), `medium` (2048), `high` (2048), `ultra` (4096) |
| `ISAAC_RADEON_STORM_SHADOW_AUTO_FIT` | `1` | Set to `0` to disable live scene BBox auto-fit |
| `ISAAC_RADEON_STORM_SHADOW_RES` | preset | Explicit shadow-map resolution override (e.g. `4096`) |
| `ISAAC_RADEON_STORM_SHADOW_EXTENT` | auto | Explicit directional half-extent in meters |
| `ISAAC_RADEON_STORM_SHADOW_DEPTH` | auto | Explicit shadow frustum depth in meters |
| `ISAAC_RADEON_STORM_SHADOW_BIAS` | auto | Explicit depth bias override (e.g. `-0.0008`) |
| `ISAAC_RADEON_STORM_SHADOW_BLUR` | auto | Explicit PCF filter width in meters (e.g. `0.015`) |

---

## 5. Troubleshooting

### Desktop has both Ryzen iGPU and discrete Radeon dGPU
Ryzen 7000/9000 CPUs expose an integrated RDNA2 iGPU (`1002:13c0` / `1002:164e`) alongside your discrete Radeon card. Pin the discrete GPU explicitly:

```bash
vulkaninfo --summary   # locate your discrete GPU vendor:device ID, e.g. 1002:747e
export MESA_VK_DEVICE_SELECT=1002:747e
export HIP_VISIBLE_DEVICES=0
```

### `/dev/kfd` permission denied or HIP finds 0 devices
```bash
ls -l /dev/kfd /dev/dri/renderD*
sudo usermod -aG video,render "$USER"
```
Log out and back in, then re-run `./scripts/setup-radeon-env.sh --doctor`.

### Shadows do not appear in a custom Kit launch command
Hydra Storm shadows require two things that `scripts/run-isaac-radeon.sh` configures automatically:
1. `--/app/useFabricSceneDelegate=false` (so OpenUSD's `UsdImagingDelegate` + `HdStLight` path is active).
2. Lights must have `UsdLux.ShadowAPI` applied with `inputs:shadow:enable = true`.

### Stale ZLUDA PTX compilation cache after upgrading ZLUDA or ROCm
```bash
rm -rf ~/.cache/zluda
```

### Headless runs hang waiting for a GUI dialog (`zenity`)
On headless terminals or CI, put `scripts/zenity-noninteractive.sh` earlier in `PATH` or pass `--no-window`.
