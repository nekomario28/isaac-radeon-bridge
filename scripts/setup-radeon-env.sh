#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/rocm-version.sh
source "$ROOT/scripts/rocm-version.sh"
MODE="doctor"
APPLY_INSTALL=0
JSON_OUT=0
REPORT_OUT=0
WITH_PATHTRACER=0
ISAAC_OVERRIDE="${ISAAC_ROOT:-}"

usage() {
  cat <<'EOF'
Usage: setup-radeon-env.sh [--doctor] [--install-deps [--yes]] [--bootstrap [--with-pathtracer]] [--install-rocm-torch] [--isaac-root PATH] [--json | --report]

Cross-distro environment doctor and one-command setup helper for isaac-radeon-bridge
on AMD Radeon Linux (Ubuntu/Debian, Fedora, Arch/CachyOS; RDNA2 / RDNA3 / RDNA3.5 / RDNA4).

Modes:
  --doctor              Inspect GPU architecture, Vulkan RADV, ROCm/HIP, /dev/kfd permissions,
                        Isaac Sim path, and shim readiness (default, read-only).
  --install-deps        Show (or with --yes, run) distro package installation commands for
                        build tools, Vulkan/RADV, LZ4, and CMake/Ninja/Rust prerequisites.
  --bootstrap           Build the native Hydra Storm shadow shim, ZLUDA RADV UUID shim,
                        P17 ray backend, and verify ZLUDA readiness if present.
  --with-pathtracer     Also build the HdRadeonPathTracer Vulkan Ray-Query Hydra plugin
                        during --bootstrap (requires Isaac Sim root).
  --install-rocm-torch  Install native ROCm PyTorch (Python 3.12) into _deps/rocm-torch so
                        unmodified `isaac-python` / `./python.sh` scripts run PyTorch GPU
                        ops natively on AMD Radeon (replacing Isaac Sim's SASS-only torch+cu128).
  --isaac-root P        Explicit Isaac Sim 6.0.1 root directory.
  --json                Emit structured JSON doctor summary (in --doctor mode).
  --report              Emit a copy-pasteable Markdown Hardware Compatibility Report
                        for GitHub Issues (.github/ISSUE_TEMPLATE/hardware_report.yml).
  -h, --help            Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --doctor)
      MODE="doctor"
      shift
      ;;
    --install-deps)
      MODE="install-deps"
      shift
      ;;
    --bootstrap)
      MODE="bootstrap"
      shift
      ;;
    --with-pathtracer)
      WITH_PATHTRACER=1
      shift
      ;;
    --install-rocm-torch)
      MODE="install-rocm-torch"
      shift
      ;;
    --yes|-y)
      APPLY_INSTALL=1
      shift
      ;;
    --isaac-root)
      [[ $# -ge 2 ]] || { echo "--isaac-root requires a path" >&2; exit 2; }
      ISAAC_OVERRIDE="$2"
      shift 2
      ;;
    --json)
      JSON_OUT=1
      shift
      ;;
    --report)
      REPORT_OUT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

detect_distro() {
  local id="unknown" id_like="" pretty="Unknown Linux"
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    source /etc/os-release
    id="${ID:-unknown}"
    id_like="${ID_LIKE:-}"
    pretty="${PRETTY_NAME:-$id}"
  fi
  local family="unknown"
  case "$id $id_like" in
    *cachyos*|*arch*|*manjaro*|*endeavouros*) family="arch" ;;
    *ubuntu*|*debian*|*pop*|*linuxmint*) family="debian" ;;
    *fedora*|*rhel*|*centos*|*rocky*|*alma*) family="fedora" ;;
    *suse*|*opensuse*) family="suse" ;;
  esac
  printf '%s|%s|%s\n' "$family" "$id" "$pretty"
}

classify_amd_pci_id() {
  local dev_hex="${1,,}"
  dev_hex="${dev_hex#0x}"
  case "$dev_hex" in
    # RDNA4 (Navi 48 / Navi 44: Radeon AI PRO R9700, RX 9070 / 9060 series)
    7551)
      echo "RDNA4|gfx1201|Radeon AI PRO R9700 32 GB (Navi 48, ROCm 6.4+ / 7.x native)"
      ;;
    7550|7552)
      echo "RDNA4|gfx1201|RX 9070 / 9070 XT / 9070 GRE (Navi 48, ROCm 6.4+ / 7.x native)"
      ;;
    7590)
      echo "RDNA4|gfx1200|RX 9060 / 9060 XT (Navi 44, ROCm 6.4+ / 7.x native)"
      ;;
    # RDNA3 (Navi 31/32/33 / RX 7000)
    744c|7448|745e)
      echo "RDNA3|gfx1100|RX 7900 / W7900 (Navi 31, ROCm native)"
      ;;
    747e|7470|7479)
      echo "RDNA3|gfx1101|RX 7700/7800 XT / W7700 (Navi 32, ROCm native)"
      ;;
    7480|7483|7489)
      echo "RDNA3|gfx1102|RX 7600 / W7600 (Navi 33, ROCm native)"
      ;;
    # RDNA3.5 / RDNA3 APUs
    1586)
      echo "RDNA3.5|gfx1151|Radeon 8060S / Strix Halo APU (unified memory, ROCm 6.4+ / 7.x)"
      ;;
    150e)
      echo "RDNA3.5|gfx1150|Radeon 890M / Strix Point APU (unified memory, ROCm 6.4+ / 7.x)"
      ;;
    1114)
      echo "RDNA3.5|gfx1152|Radeon 860M/840M / Krackan Point APU (unified memory, ROCm 6.4+ / 7.x)"
      ;;
    15bf|15c8)
      echo "RDNA3|gfx1103|Radeon 780M/760M APU (auto HSA_OVERRIDE_GFX_VERSION=11.0.0)"
      ;;
    # RDNA2 (Navi 21/22/23/24 / RX 6000)
    73af|73bf|73a5|73a3)
      echo "RDNA2|gfx1030|RX 6800/6900/6950 XT (Navi 21, ROCm native)"
      ;;
    73df|73da|73db|73dc|73dd|73de)
      echo "RDNA2|gfx1031|RX 6700/6750 XT (Navi 22, set HSA_OVERRIDE_GFX_VERSION=10.3.0)"
      ;;
    73ef|73ff|73e3)
      echo "RDNA2|gfx1032|RX 6600/6650 XT (Navi 23, set HSA_OVERRIDE_GFX_VERSION=10.3.0)"
      ;;
    743f|7422)
      echo "RDNA2|gfx1034|RX 6400/6500 XT (Navi 24, Vulkan OK; ROCm limited)"
      ;;
    13c0|164e|1681|1638)
      echo "RDNA2_IGPU|gfx1036|Ryzen 7000/9000 iGPU (select discrete Radeon dGPU via MESA_VK_DEVICE_SELECT)"
      ;;
    *)
      echo "AMD_UNKNOWN|unknown|AMD GPU device 1002:${dev_hex} (check rocminfo / vulkaninfo)"
      ;;
  esac
}

detect_amd_gpus() {
  local found=0
  for card in /sys/class/drm/card[0-9]*; do
    [[ -f "$card/device/vendor" && -f "$card/device/device" ]] || continue
    local vendor dev pci_slot
    vendor="$(cat "$card/device/vendor" 2>/dev/null || true)"
    [[ "${vendor,,}" == "0x1002" ]] || continue
    dev="$(cat "$card/device/device" 2>/dev/null || true)"
    dev="${dev#0x}"
    pci_slot="$(basename "$(readlink -f "$card/device")" 2>/dev/null || echo unknown)"
    local cls
    cls="$(classify_amd_pci_id "$dev")"
    printf '%s|%s|%s|%s\n' "$(basename "$card")" "1002:${dev,,}" "$pci_slot" "$cls"
    found=1
  done
  if (( found == 0 )); then
    echo "none|none|none|NONE|none|No AMD GPU found in /sys/class/drm"
  fi
}

find_isaac_root() {
  local candidates=() saved_cfg saved_root=""
  [[ -n "$ISAAC_OVERRIDE" ]] && candidates+=("$ISAAC_OVERRIDE")
  saved_cfg="${XDG_CONFIG_HOME:-$HOME/.config}/isaac-radeon-bridge/isaac_root"
  if [[ -r "$saved_cfg" ]]; then
    saved_root="$(head -n 1 "$saved_cfg" | tr -d '\r\n')"
    [[ -n "$saved_root" ]] && candidates+=("$saved_root")
  fi
  candidates+=("$HOME/isaacsim" "/data/isaacsim" "/opt/isaacsim" "/isaac-sim")
  local dir
  for dir in "${candidates[@]}"; do
    if [[ -x "$dir/kit/kit" || ( -d "$dir/exts" && -d "$dir/extscache" ) ]]; then
      printf '%s\n' "$dir"
      return 0
    fi
  done
  # Also detect `pip install isaacsim` inside active or local virtualenv.
  if [[ -r "$ROOT/scripts/radeon-compat-env.sh" ]]; then
    # shellcheck source=scripts/radeon-compat-env.sh
    source "$ROOT/scripts/radeon-compat-env.sh"
    isaac_radeon_detect_pip_isaac_root && return 0
  fi
  return 1
}

distro_install_cmd() {
  local family="$1"
  case "$family" in
    debian)
      cat <<'EOF'
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config git git-lfs curl \
  python3 python3-venv python3-pip glslang-tools \
  mesa-vulkan-drivers vulkan-tools libvulkan-dev liblz4-dev
EOF
      ;;
    fedora)
      cat <<'EOF'
sudo dnf install -y \
  gcc gcc-c++ cmake ninja-build pkgconf-pkg-config git git-lfs curl \
  python3 python3-pip glslang \
  mesa-vulkan-drivers vulkan-tools vulkan-loader-devel lz4-devel
EOF
      ;;
    arch)
      cat <<'EOF'
sudo pacman -S --needed \
  base-devel cmake ninja pkgconf git git-lfs curl \
  python glslang vulkan-radeon vulkan-tools vulkan-headers lz4 openimagedenoise
EOF
      ;;
    suse)
      cat <<'EOF'
sudo zypper install -y \
  gcc gcc-c++ cmake ninja pkg-config git git-lfs curl \
  python3 glslang-devel Mesa-vulkan-device-select libvulkan1 vulkan-tools vulkan-devel liblz4-devel
EOF
      ;;
    *)
      cat <<'EOF'
# Install: C/C++ toolchain, cmake, ninja, git, git-lfs, glslangValidator, python3,
# Mesa RADV Vulkan ICD, vulkaninfo, liblz4, and ROCm HIP runtime (for ZLUDA/Newton GPU).
EOF
      ;;
  esac
}

if [[ "$MODE" == "install-deps" ]]; then
  IFS='|' read -r family distro_id pretty <<<"$(detect_distro)"
  cmd="$(distro_install_cmd "$family")"
  echo "Detected distro: $pretty (family=$family, id=$distro_id)"
  echo ""
  echo "Required system packages:"
  echo "$cmd"
  if [[ ! -f /opt/rocm/lib/libamdhip64.so && ! -f /usr/lib/libamdhip64.so && ! -f /usr/lib64/libamdhip64.so ]]; then
    echo ""
    echo "Optional (recommended for GPU-PhysX / Warp / Isaac Lab): ROCm HIP runtime not detected."
    case "$family" in
      arch)   echo "  Arch/CachyOS : sudo pacman -S --needed rocm-hip-runtime" ;;
      debian) echo "  Ubuntu/Debian: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/ (install hip-runtime-amd)" ;;
      fedora) echo "  Fedora       : sudo dnf install -y rocm-hip" ;;
    esac
  fi
  if (( APPLY_INSTALL == 1 )); then
    [[ "$family" != "unknown" ]] || { echo "Cannot auto-install on unknown distro." >&2; exit 2; }
    echo ""
    echo "Running package install..."
    bash -c "$cmd"
  else
    echo ""
    echo "Dry-run only. Re-run with '--install-deps --yes' to execute."
  fi
  exit 0
fi

if [[ "$MODE" == "bootstrap" ]]; then
  if [[ "${ISAAC_RADEON_NO_PREBUILT:-0}" != "1" && -x "$ROOT/scripts/install-prebuilt-bundle.sh" ]]; then
    if [[ ! -f "$ROOT/_deps/zluda-v7-preview.3/zluda/libcuda.so.1" \
       || ! -f "$ROOT/build/p17/libisaac_radeon_vulkan_ray.so" \
       || ( "$WITH_PATHTRACER" -eq 1 && ! -f "$ROOT/build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so" ) ]]; then
      echo "=== Checking prebuilt release bundle (fast-path) ==="
      "$ROOT/scripts/install-prebuilt-bundle.sh" || echo "No matching prebuilt bundle available; building locally."
    fi
  fi

  echo "=== Building native Hydra Storm shadow-map bridge ==="
  shadow_so="$("$ROOT/scripts/ensure-pxr-storm-shadow-shim.sh")"
  echo "STORM_SHADOW_SHIM=$shadow_so"

  echo "=== Building ZLUDA RADV Vulkan UUID shim ==="
  uuid_so="$("$ROOT/scripts/ensure-zluda-radv-uuid-shim.sh")"
  echo "ZLUDA_UUID_SHIM=$uuid_so"

  echo "=== Building Vulkan Ray-Query P17 GPU sensor backend ==="
  if "$ROOT/scripts/ensure-p17-ray-backend.sh"; then
    echo "P17_RAY_BACKEND=OK"
  else
    echo "P17_RAY_BACKEND=skipped (install glslang/vulkan-headers to enable GPU Camera/LiDAR routing)" >&2
  fi

  if [[ -f "$ROOT/_deps/zluda-v7-preview.3/zluda/libcuda.so.1" ]]; then
    echo "ZLUDA_PRESENT=$ROOT/_deps/zluda-v7-preview.3/zluda"
  elif [[ -f /opt/rocm/lib/libamdhip64.so || -f /usr/lib/libamdhip64.so || -f /usr/lib64/libamdhip64.so ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
      echo "ZLUDA_PRESENT=needs-cargo (no prebuilt bundle matched this distro/ROCm ABI; install Rust via 'curl --proto =https --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y' and re-run, or set ISAAC_RADEON_DISABLE_ZLUDA=1)" >&2
    else
      echo "=== Bootstrapping patched ZLUDA runtime ==="
      if zluda_dir="$("$ROOT/scripts/bootstrap-zluda.sh")"; then
        echo "ZLUDA_PRESENT=$zluda_dir"
      else
        echo "ZLUDA_PRESENT=failed (install rustc/cargo + git-lfs or set ISAAC_RADEON_DISABLE_ZLUDA=1)" >&2
      fi
    fi
  else
    echo "ZLUDA_PRESENT=missing (install ROCm HIP runtime for GPU-PhysX / Warp / Isaac Lab)"
  fi

  if (( WITH_PATHTRACER == 1 )) || [[ -f "$ROOT/build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so" ]]; then
    boot_isaac_root="$(find_isaac_root || true)"
    has_prebuilt_pt=0
    if [[ -f "$ROOT/build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so" \
       && -f "$ROOT/build/hd-radeon-pathtracer/plugin/libradeon_pathtracer_engine.so" \
       && -f "$ROOT/build/hd-radeon-pathtracer/plugin/plugInfo.json" \
       && -f "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer.comp.spv" ]]; then
      has_prebuilt_pt=1
    fi
    if [[ ( -n "$boot_isaac_root" || "$has_prebuilt_pt" -eq 1 ) && -x "$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" ]]; then
      echo "=== Preparing HdRadeonPathTracer Hydra Render Delegate ==="
      if pt_dir="$("$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" "${boot_isaac_root:-}")"; then
        echo "HD_RADEON_PATHTRACER=$pt_dir"
      else
        echo "HD_RADEON_PATHTRACER=failed" >&2
      fi
    elif (( WITH_PATHTRACER == 1 )); then
      echo "HD_RADEON_PATHTRACER=skipped (Isaac Sim root not found yet; install Isaac Sim at ~/isaacsim or re-run with --isaac-root /path/to/isaacsim)" >&2
    fi
  fi

  echo "BOOTSTRAP_READY=1"
  exit 0
fi

if [[ "$MODE" == "install-rocm-torch" ]]; then
  rocm_torch_dir="${ISAAC_RADEON_ROCM_TORCH_DIR:-$ROOT/_deps/rocm-torch}"
  rocm_idx="${PYTORCH_ROCM_INDEX:-}"
  rocm_spec="${PYTORCH_ROCM_SPEC:-}"
  if [[ -z "$rocm_idx" ]]; then
    # Host ROCm release -> matching wheel: rocm10.x (torch==2.16.0+rocm10.2 on ROCm 10.2),
    # rocm7.1 (torch==2.11.0+rocm7.1; rocm7.2 on gfx115x APUs), or torch==2.9.1+rocm6.4.
    IFS='|' read -r rocm_idx _default_rocm_spec <<<"$(isaac_radeon_default_rocm_torch)"
    rocm_spec="${rocm_spec:-$_default_rocm_spec}"
  else
    rocm_spec="${rocm_spec:-torch}"
  fi
  isaac_root="$(find_isaac_root || true)"
  py312="${ISAAC_RADEON_ROCM_TORCH_PYTHON:-}"
  if [[ -z "$py312" && -n "$isaac_root" && -x "$isaac_root/kit/python/bin/python3" ]]; then
    py312="$isaac_root/kit/python/bin/python3"
  fi
  [[ -n "$py312" ]] || py312="$(command -v python3.12 || command -v python3 || true)"
  mkdir -p "$rocm_torch_dir"
  echo "=== Installing native ROCm PyTorch overlay ($rocm_spec -> $rocm_torch_dir) ==="
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${py312:-3.12}" --target "$rocm_torch_dir" --index-url "$rocm_idx" "$rocm_spec"
  elif [[ -n "$py312" && -x "$py312" ]]; then
    "$py312" -m pip install --target "$rocm_torch_dir" --index-url "$rocm_idx" "$rocm_spec"
  else
    echo "Neither uv nor Python 3.12 with pip was found." >&2
    exit 2
  fi
  echo "ROCM_TORCH_OVERLAY=$rocm_torch_dir"
  exit 0
fi

# Default: --doctor
IFS='|' read -r family distro_id pretty <<<"$(detect_distro)"
gpu_lines="$(detect_amd_gpus)"
isaac_root="$(find_isaac_root || true)"
has_kfd=0
kfd_rw=0
[[ -e /dev/kfd ]] && has_kfd=1
[[ -r /dev/kfd && -w /dev/kfd ]] && kfd_rw=1
has_rocm=0
[[ -f /opt/rocm/lib/libamdhip64.so || -f /usr/lib/libamdhip64.so || -f /usr/lib64/libamdhip64.so ]] && has_rocm=1
has_vulkaninfo=0
radv_detected=0
ray_query_detected=0
if command -v vulkaninfo >/dev/null 2>&1; then
  has_vulkaninfo=1
  vk_summary="$(vulkaninfo --summary 2>/dev/null || true)"
  grep -qi "radv" <<<"$vk_summary" && radv_detected=1
  vk_ext="$(vulkaninfo 2>/dev/null | grep -m 1 "VK_KHR_ray_query" || true)"
  [[ -n "$vk_ext" ]] && ray_query_detected=1
fi
has_zluda=0
[[ -f "${ISAAC_RADEON_ZLUDA_DIR:-$ROOT/_deps/zluda-v7-preview.3/zluda}/libcuda.so.1" ]] && has_zluda=1
has_shadow_shim=0
[[ -f "$ROOT/build/pxr-storm-shadow-shim/libisaac-pxr-storm-shadow-shim.so" ]] && has_shadow_shim=1
has_p17_ray=0
[[ -f "$ROOT/build/p17/libisaac_radeon_vulkan_ray.so" && -f "$ROOT/build/p17/shaders/ray-query.comp.spv" ]] && has_p17_ray=1
has_pathtracer=0
[[ -f "$ROOT/build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so" \
   && -f "$ROOT/build/hd-radeon-pathtracer/plugin/plugInfo.json" \
   && -f "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer.comp.spv" \
   && -f "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer-denoise.comp.spv" ]] && has_pathtracer=1
has_kitless_pt=0
[[ -f "$ROOT/build/hd-radeon-pathtracer/plugin/libradeon_pathtracer_engine.so" ]] && has_kitless_pt=1
has_cxx=0
command -v g++ >/dev/null 2>&1 && has_cxx=1
kernel_rel="$(uname -r 2>/dev/null || echo unknown)"
mesa_ver=""
if [[ -n "${vk_summary:-}" ]]; then
  mesa_ver="$(grep -m 1 -oE 'Mesa [0-9]+\.[0-9]+\.[0-9]+[^[:space:])]*' <<<"$vk_summary" || true)"
fi
# ROCm 10 keeps .info/version under /opt/rocm/core-<ver>/, not /opt/rocm/ (see rocm-version.sh).
rocm_ver="$(isaac_radeon_rocm_version)"
bridge_ver="$(tr -d '\r\n' < "$ROOT/VERSION" 2>/dev/null || echo unknown)"
bridge_sha="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
rocm_torch_dir=""
for _rt in "${ISAAC_RADEON_ROCM_TORCH_DIR:-}" "$ROOT/_deps/rocm-torch" "$ROOT/_deps/isaaclab-venv/lib/python3.12/site-packages"; do
  if [[ -n "$_rt" && -f "$_rt/torch/lib/libtorch_hip.so" && -f "$_rt/torch/_C.cpython-312-x86_64-linux-gnu.so" ]]; then
    rocm_torch_dir="$_rt"
    break
  fi
done

if (( JSON_OUT == 1 )); then
  python3 - "$family" "$distro_id" "$pretty" "$isaac_root" "$has_kfd" "$kfd_rw" "$has_rocm" "$has_vulkaninfo" "$radv_detected" "$ray_query_detected" "$has_zluda" "$has_shadow_shim" "$has_p17_ray" "$has_pathtracer" "$has_kitless_pt" "$has_cxx" "$rocm_torch_dir" "$kernel_rel" "$mesa_ver" "$rocm_ver" "$bridge_ver" "$bridge_sha" "$gpu_lines" <<'PY'
import json, sys
(family, distro_id, pretty, isaac_root, has_kfd, kfd_rw, has_rocm,
 has_vk, radv, ray_q, zluda, shadow, p17_ray, pathtracer, kitless_pt, cxx,
 rocm_torch_dir, kernel_rel, mesa_ver, rocm_ver, bridge_ver, bridge_sha, gpu_lines) = sys.argv[1:]
gpus = []
for line in gpu_lines.splitlines():
    parts = line.split("|")
    if len(parts) >= 6 and parts[0] != "none":
        gpus.append({
            "card": parts[0],
            "pci_id": parts[1],
            "pci_slot": parts[2],
            "arch": parts[3],
            "gfx": parts[4],
            "note": parts[5],
        })
print(json.dumps({
    "bridge_version": bridge_ver,
    "bridge_sha": bridge_sha,
    "distro": {"family": family, "id": distro_id, "pretty": pretty},
    "kernel": kernel_rel,
    "mesa_version": mesa_ver or None,
    "rocm_version": rocm_ver or None,
    "gpus": gpus,
    "isaac_root": isaac_root or None,
    "kfd_present": has_kfd == "1",
    "kfd_accessible": kfd_rw == "1",
    "rocm_hip_found": has_rocm == "1",
    "rocm_torch_overlay": rocm_torch_dir or None,
    "vulkaninfo_found": has_vk == "1",
    "mesa_radv_detected": radv == "1",
    "vk_khr_ray_query": ray_q == "1",
    "zluda_present": zluda == "1",
    "storm_shadow_shim_built": shadow == "1",
    "p17_ray_backend_built": p17_ray == "1",
    "hd_radeon_pathtracer_built": pathtracer == "1",
    "kitless_pathtracer_engine_built": kitless_pt == "1",
    "cxx_compiler_found": cxx == "1",
}, indent=2, sort_keys=True))
PY
  exit 0
fi

if (( REPORT_OUT == 1 )); then
  cat <<EOF
### Hardware Compatibility Report (\`isaac-radeon-bridge\` \`v${bridge_ver}\` @ \`${bridge_sha}\`)

- **Distro**: ${pretty} (\`family=${family}\`, \`id=${distro_id}\`)
- **Kernel**: \`${kernel_rel}\`
- **Mesa RADV**: ${mesa_ver:-not detected} (\`VK_KHR_ray_query\`: $([[ $ray_query_detected -eq 1 ]] && echo PASS || echo MISSING))
- **ROCm / HIP**: ${rocm_ver:-unknown} (\`libamdhip64\`: $([[ $has_rocm -eq 1 ]] && echo OK || echo MISSING), \`/dev/kfd rw\`: $([[ $kfd_rw -eq 1 ]] && echo OK || echo MISSING))
- **Isaac Sim Root**: \`${isaac_root:-NOT FOUND}\`

#### Detected AMD GPUs
| Card | PCI ID | PCI Slot | Architecture | Target | Note |
|---|---|---|---|---|---|
EOF
  while IFS='|' read -r card pci_id slot arch gfx note; do
    echo "| \`${card}\` | \`${pci_id}\` | \`${slot}\` | ${arch} | \`${gfx}\` | ${note} |"
  done <<<"$gpu_lines"
  cat <<EOF

#### Component Readiness
- ZLUDA runtime (\`libcuda.so.1\`): $([[ $has_zluda -eq 1 ]] && echo OK || echo MISSING)
- ROCm PyTorch overlay: $([[ -n "$rocm_torch_dir" ]] && echo "OK (\`${rocm_torch_dir}\`)" || echo "not installed")
- Storm shadow shim: $([[ $has_shadow_shim -eq 1 ]] && echo OK || echo MISSING)
- P17 Vulkan ray backend: $([[ $has_p17_ray -eq 1 ]] && echo OK || echo MISSING)
- \`HdRadeonPathTracer\` Hydra plugin: $([[ $has_pathtracer -eq 1 ]] && echo OK || echo MISSING)
- Kitless \`libradeon_pathtracer_engine.so\`: $([[ $has_kitless_pt -eq 1 ]] && echo OK || echo MISSING)

#### Active Environment Overrides
\`\`\`text
HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-<auto>}
MESA_VK_DEVICE_SELECT=${MESA_VK_DEVICE_SELECT:-<auto>}
ISAAC_RADEON_VK_DEVICE=${ISAAC_RADEON_VK_DEVICE:-<auto>}
HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-<unset>}
\`\`\`
EOF
  exit 0
fi

echo "=== isaac-radeon-bridge Environment Doctor ==="
echo "Distro          : $pretty (family=$family)"
echo "AMD GPUs:"
while IFS='|' read -r card pci_id slot arch gfx note; do
  echo "  - $card  [$pci_id @ $slot]  $arch ($gfx) — $note"
done <<<"$gpu_lines"
echo "Mesa RADV Vulkan: $([[ $radv_detected -eq 1 ]] && echo OK || echo 'NOT DETECTED (install Mesa RADV + vulkaninfo)')"
echo "VK_KHR_ray_query: $([[ $ray_query_detected -eq 1 ]] && echo OK || echo 'NOT DETECTED')"
echo "ROCm HIP runtime: $([[ $has_rocm -eq 1 ]] && echo OK || echo 'NOT FOUND (required for ZLUDA / Newton GPU physics)')"
echo "/dev/kfd access : $([[ $kfd_rw -eq 1 ]] && echo OK || ([[ $has_kfd -eq 1 ]] && echo 'PERMISSION DENIED (add user to video,render groups)' || echo 'MISSING (amdgpu kernel driver / ROCm KFD required)'))"
echo "C++ compiler    : $([[ $has_cxx -eq 1 ]] && echo OK || echo 'MISSING (install g++)')"
echo "Isaac Sim root  : ${isaac_root:-NOT FOUND (set ISAAC_ROOT=/path/to/isaacsim or activate your pip venv)}"
echo "ZLUDA runtime   : $([[ $has_zluda -eq 1 ]] && echo OK || echo 'NOT INSTALLED (run ./scripts/setup-radeon-env.sh --bootstrap)')"
echo "ROCm PyTorch    : ${rocm_torch_dir:-NOT INSTALLED (optional; run ./scripts/setup-radeon-env.sh --install-rocm-torch for GPU torch in isaac-python)}"
echo "Storm shadow so : $([[ $has_shadow_shim -eq 1 ]] && echo OK || echo 'NOT BUILT YET (auto-built on first run or --bootstrap)')"
echo "P17 ray backend : $([[ $has_p17_ray -eq 1 ]] && echo OK || echo 'NOT BUILT YET (run ./scripts/setup-radeon-env.sh --bootstrap)')"
echo "Radeon PathTracer: $([[ $has_pathtracer -eq 1 ]] && echo OK || echo 'NOT BUILT YET (run ./scripts/ensure-hd-radeon-pathtracer.sh)')"
echo ""
echo "Recommended next steps:"
if (( has_cxx == 0 || radv_detected == 0 )); then
  echo "  1. Install system deps: ./scripts/setup-radeon-env.sh --install-deps --yes"
fi
if (( has_kfd == 1 && kfd_rw == 0 )); then
  echo "  - Fix KFD permission : sudo usermod -aG video,render \"$USER\" && newgrp render"
fi
if (( has_shadow_shim == 0 || has_p17_ray == 0 || has_zluda == 0 )); then
  echo "  - Setup binaries     : ./scripts/setup-radeon-env.sh --bootstrap"
fi
if [[ -n "$isaac_root" ]]; then
  echo "  - Launch Isaac Sim   : ./isaac-sim.sh"
  echo "  - Run Python scripts : ./python.sh your_script.py"
else
  echo "  - Point to Isaac Sim : export ISAAC_ROOT=/path/to/isaacsim  (or activate a virtualenv with pip install isaacsim)"
fi
