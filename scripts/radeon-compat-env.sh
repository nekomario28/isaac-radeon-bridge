#!/usr/bin/env bash
# Shared Radeon compatibility environment loader for official-parity Isaac Sim entrypoints.
# Sourced by ./isaac-sim.sh, ./isaac-sim.newton.sh, ./python.sh, ./setup_python_env.sh,
# and ./setup_ros_env.sh.

isaac_radeon_resolve_repo_root() {
  local src="${BASH_SOURCE[0]}"
  local dir
  dir="$(cd "$(dirname "$src")/.." && pwd)"
  printf '%s\n' "$dir"
}

isaac_radeon_detect_pip_isaac_root() {
  local py_cand="" pkg_dir=""
  for py_cand in \
    "${PYTHONEXE:-}" \
    "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" \
    "$PWD/.venv/bin/python" \
    "$(command -v python3 2>/dev/null || true)"
  do
    [[ -n "$py_cand" && -x "$py_cand" ]] || continue
    pkg_dir="$("$py_cand" -c '
import importlib.util, pathlib, sys
spec = importlib.util.find_spec("isaacsim")
if spec and spec.submodule_search_locations:
    p = pathlib.Path(next(iter(spec.submodule_search_locations))).resolve()
    if (p / "kit" / "kit").is_file() or (p / "extscache").is_dir() or (p / "exts").is_dir():
        print(p)
' 2>/dev/null || true)"
    if [[ -n "$pkg_dir" && -d "$pkg_dir" ]]; then
      export ISAAC_RADEON_PIP_PYTHON="$py_cand"
      printf '%s\n' "$pkg_dir"
      return 0
    fi
  done
  return 1
}

isaac_radeon_detect_isaac_root() {
  local cand src src_dir saved_cfg saved_root=""
  local -a cands=(
    "${ISAAC_ROOT:-}"
    "${ISAAC:-}"
    "${ISAAC_PATH:-}"
  )
  # If invoked via a symlink installed inside a custom Isaac Sim directory
  # (./install.sh / --install-in-isaac), prefer that enclosing directory before
  # falling back to default paths.
  for src in "${BASH_SOURCE[@]}"; do
    [[ -n "$src" ]] || continue
    src_dir="$(cd "$(dirname "$src")" 2>/dev/null && pwd || true)"
    [[ -n "$src_dir" ]] && cands+=("$src_dir")
  done
  saved_cfg="${XDG_CONFIG_HOME:-$HOME/.config}/isaac-radeon-bridge/isaac_root"
  if [[ -r "$saved_cfg" ]]; then
    saved_root="$(head -n 1 "$saved_cfg" | tr -d '\r\n')"
    [[ -n "$saved_root" ]] && cands+=("$saved_root")
  fi
  cands+=(
    "$HOME/isaacsim"
    "/data/isaacsim"
    "/opt/isaacsim"
    "/isaac-sim"
  )
  for cand in "${cands[@]}"; do
    if [[ -n "$cand" && ( -x "$cand/kit/kit" || ( -d "$cand/exts" && -d "$cand/extscache" ) ) ]]; then
      printf '%s\n' "$(cd "$cand" && pwd)"
      return 0
    fi
  done
  # Fall back to detecting `pip install isaacsim` inside an active or local virtualenv.
  if isaac_radeon_detect_pip_isaac_root; then
    return 0
  fi
  return 1
}

isaac_radeon_preflight_hint() {
  [[ "${ISAAC_RADEON_QUIET_PREFLIGHT:-0}" == "1" ]] && return 0
  if [[ -e /dev/kfd && ( ! -r /dev/kfd || ! -w /dev/kfd ) ]]; then
    echo "isaac-radeon-bridge: /dev/kfd is not accessible. Run: sudo usermod -aG video,render \"\$USER\" && newgrp render" >&2
  fi
}

# The caller's Warp pin around a `source common-env.sh`, which sets a default when there is none.
# save:    remembers the value, whether it was a default of this shell, and nothing else
# restore: puts back exactly that. A value this shell had only as a default (an earlier
#          `source common-env.sh` here) goes back as a default: not exported, flag 1. An exported
#          value came from the environment, so it is explicit whatever flag was inherited with it.
isaac_radeon_warp_state_save() {
  _IRB_WARP_VER_WAS_SET=0 _IRB_WARP_VER="" _IRB_WARP_DEFAULTED=0
  if [[ -v ISAAC_RADEON_WARP_VERSION ]]; then
    _IRB_WARP_VER_WAS_SET=1
    _IRB_WARP_VER="$ISAAC_RADEON_WARP_VERSION"
    if [[ "${ISAAC_RADEON_WARP_VERSION_DEFAULTED:-0}" == "1" \
          && "$(declare -p ISAAC_RADEON_WARP_VERSION 2>/dev/null)" != "declare -x"* ]]; then
      _IRB_WARP_DEFAULTED=1
    fi
  fi
}

isaac_radeon_warp_state_restore() {
  if [[ "${_IRB_WARP_VER_WAS_SET:-0}" == "1" ]]; then
    if [[ "$_IRB_WARP_DEFAULTED" == "1" ]]; then
      export -n ISAAC_RADEON_WARP_VERSION 2>/dev/null || true
      ISAAC_RADEON_WARP_VERSION="$_IRB_WARP_VER"
    else
      export ISAAC_RADEON_WARP_VERSION="$_IRB_WARP_VER"
    fi
    ISAAC_RADEON_WARP_VERSION_DEFAULTED="$_IRB_WARP_DEFAULTED"
    export -n ISAAC_RADEON_WARP_VERSION_DEFAULTED
  else
    unset ISAAC_RADEON_WARP_VERSION ISAAC_RADEON_WARP_VERSION_DEFAULTED
  fi
  unset _IRB_WARP_VER_WAS_SET _IRB_WARP_VER _IRB_WARP_DEFAULTED
}

isaac_radeon_configure_runtime_env() {
  local root="${1:-$(isaac_radeon_resolve_repo_root)}"
  local isaac="${2:-}"
  if [[ -z "$isaac" ]]; then
    isaac="$(isaac_radeon_detect_isaac_root 2>/dev/null || true)"
    if [[ -z "$isaac" && "${ISAAC_RADEON_ALLOW_NO_ISAAC:-0}" != "1" ]]; then
      echo "isaac-radeon-bridge: Isaac Sim installation not found." >&2
      echo "Set ISAAC_ROOT to your Isaac Sim directory (containing kit/kit)." >&2
      return 2
    fi
  fi

  # gfx115x APUs (Strix Halo / Strix Point / Krackan): MIOpen's default exhaustive find fails on the first
  # convolution ("Invalid elapsed time", miopenStatusUnknownError; seen with the rocm7.2 and rocm10.2 PyTorch
  # wheels on a Radeon 8060S). FAST find works. An explicit MIOPEN_FIND_MODE is respected.
  if [[ -z "${MIOPEN_FIND_MODE:-}" && -r "$root/scripts/rocm-version.sh" ]]; then
    # shellcheck source=scripts/rocm-version.sh
    source "$root/scripts/rocm-version.sh"
    if isaac_radeon_host_is_gfx115x; then
      export MIOPEN_FIND_MODE=FAST
    fi
  fi

  # Preserve caller's shell options (so `source setup_python_env.sh` in an
  # interactive bash shell never leaks `set -euo pipefail` from common-env.sh),
  # plus caller's PYTHONNOUSERSITE / ISAAC_RADEON_WARP_VERSION.
  local _irb_had_e=0 _irb_had_u=0 _irb_had_pipefail=0
  [[ $- == *e* ]] && _irb_had_e=1
  [[ $- == *u* ]] && _irb_had_u=1
  if [[ -n "${BASH_VERSION:-}" ]]; then
    shopt -qo pipefail && _irb_had_pipefail=1
  fi

  local py_no_user_was_set=0 saved_py_no_user=""
  if [[ -v PYTHONNOUSERSITE ]]; then
    py_no_user_was_set=1
    saved_py_no_user="$PYTHONNOUSERSITE"
  fi
  isaac_radeon_warp_state_save

  # shellcheck source=scripts/common-env.sh
  source "$root/scripts/common-env.sh"
  (( _irb_had_e == 0 )) && set +e
  (( _irb_had_u == 0 )) && set +u
  if [[ -n "${BASH_VERSION:-}" ]] && (( _irb_had_pipefail == 0 )); then
    set +o pipefail
  fi

  isaac_radeon_select_vulkan_device
  isaac_radeon_apply_rocm_arch_overrides

  if (( py_no_user_was_set == 1 )); then
    export PYTHONNOUSERSITE="$saved_py_no_user"
  else
    unset PYTHONNOUSERSITE
  fi
  isaac_radeon_warp_state_restore

  export ISAAC_RADEON_BRIDGE_ROOT="$root"
  if [[ -n "$isaac" ]]; then
    export ISAAC_ROOT="$isaac"
    export ISAAC_PATH="$isaac"
    if [[ ! -x "$isaac/kit/python/bin/python3" && -z "${ISAAC_RADEON_PIP_PYTHON:-}" ]]; then
      local _py_cand=""
      for _py_cand in "${PYTHONEXE:-}" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "$PWD/.venv/bin/python" "$(command -v python3 2>/dev/null || true)"; do
        if [[ -n "$_py_cand" && -x "$_py_cand" ]] && "$_py_cand" -c "import isaacsim" >/dev/null 2>&1; then
          export ISAAC_RADEON_PIP_PYTHON="$_py_cand"
          break
        fi
      done
    fi
    export CARB_APP_PATH="$isaac/kit"
  fi
  export EXP_PATH="$root/compat/apps"
  export RESOURCE_NAME="${RESOURCE_NAME:-IsaacSim}"
  # Enable transparent Vulkan Ray-Query Camera/LidarRtx and Replicator SDG compatibility hooks by default
  # for official Isaac Sim scripts & examples (opt out with =0).
  export ISAAC_RADEON_SENSOR_COMPAT="${ISAAC_RADEON_SENSOR_COMPAT:-1}"
  export ISAAC_RADEON_REPLICATOR_COMPAT="${ISAAC_RADEON_REPLICATOR_COMPAT:-1}"

  # Configure bounded ZLUDA + PCI-scoped RADV UUID shim (opt-out via ISAAC_RADEON_DISABLE_ZLUDA=1).
  if [[ "${ISAAC_RADEON_DISABLE_ZLUDA:-0}" != "1" ]]; then
    isaac_radeon_preflight_hint
    local zluda_dir="${ISAAC_RADEON_ZLUDA_DIR:-}"
    if [[ -z "$zluda_dir" && -x "$root/scripts/bootstrap-zluda.sh" ]]; then
      local zluda_err=""
      if ! zluda_dir="$("$root/scripts/bootstrap-zluda.sh" 2>"${TMPDIR:-/tmp}/.isaac-radeon-zluda-err.$$")"; then
        zluda_err="$(tail -n 3 "${TMPDIR:-/tmp}/.isaac-radeon-zluda-err.$$" 2>/dev/null || true)"
        zluda_dir=""
      fi
      rm -f "${TMPDIR:-/tmp}/.isaac-radeon-zluda-err.$$"
      if [[ -z "$zluda_dir" && "${ISAAC_RADEON_QUIET_PREFLIGHT:-0}" != "1" ]]; then
        echo "isaac-radeon-bridge: ZLUDA runtime not ready (${zluda_err:-run ./scripts/setup-radeon-env.sh --bootstrap})." >&2
      fi
    fi
    if [[ -n "$zluda_dir" && -f "$zluda_dir/libcuda.so.1" ]]; then
      local pci_id="${ISAAC_RADEON_VK_DEVICE:-}"
      if [[ -z "$pci_id" && -n "${MESA_VK_DEVICE_SELECT:-}" ]]; then
        pci_id="${MESA_VK_DEVICE_SELECT%!}"
      fi
      local pci_bus="" vulkan_uuid=""
      if [[ -n "$pci_id" ]] && command -v lspci >/dev/null 2>&1; then
        pci_bus="$(lspci -Dnn 2>/dev/null | awk -v id="[$pci_id]" '
          !found && index(tolower($0), tolower(id)) { print $1; found=1 }
        ')"
      fi
      if command -v vulkaninfo >/dev/null 2>&1; then
        vulkan_uuid="$(vulkaninfo --summary 2>/dev/null | awk '
          !found && /^[[:space:]]*deviceUUID[[:space:]]*=/ {
            sub(/^[^=]*=[[:space:]]*/, "", $0); print $0; found=1
          }
        ')"
      fi
      local uuid_shim=""
      if [[ -x "$root/scripts/ensure-zluda-radv-uuid-shim.sh" ]]; then
        uuid_shim="$("$root/scripts/ensure-zluda-radv-uuid-shim.sh" 2>/dev/null || true)"
      fi
      export ISAAC_RADEON_ZLUDA_DIR="$zluda_dir"
      [[ -n "$pci_bus" ]] && export ISAAC_RADEON_ZLUDA_PCI_BUS_ID="$pci_bus"
      [[ -n "$vulkan_uuid" ]] && export ISAAC_RADEON_VULKAN_DEVICE_UUID="$vulkan_uuid"
      if [[ -z "${HIP_VISIBLE_DEVICES:-}" ]]; then
        if [[ -n "${ISAAC_RADEON_HIP_DEVICE_INDEX:-}" ]]; then
          export HIP_VISIBLE_DEVICES="$ISAAC_RADEON_HIP_DEVICE_INDEX"
        else
          export HIP_VISIBLE_DEVICES="$(isaac_radeon_detect_hip_dgpu_index)"
        fi
      fi
      if [[ -n "$uuid_shim" && -f "$uuid_shim" ]]; then
        case ":${LD_PRELOAD:-}:" in
          *":$uuid_shim:"*) ;;
          *) export LD_PRELOAD="$uuid_shim${LD_PRELOAD:+:$LD_PRELOAD}" ;;
        esac
      fi
      case ":${LD_LIBRARY_PATH:-}:" in
        *":$zluda_dir:"*) ;;
        *) export LD_LIBRARY_PATH="$zluda_dir:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
      esac
    fi
  fi

  # Configure native Hydra Storm dynamic shadow-map shim (opt-out via ISAAC_RADEON_DISABLE_STORM_SHADOWS=1).
  if [[ "${ISAAC_RADEON_DISABLE_STORM_SHADOWS:-0}" != "1" ]]; then
    local shadow_shim=""
    if [[ -x "$root/scripts/ensure-pxr-storm-shadow-shim.sh" ]]; then
      shadow_shim="$("$root/scripts/ensure-pxr-storm-shadow-shim.sh" 2>/dev/null || true)"
    fi
    if [[ -n "$shadow_shim" && -f "$shadow_shim" ]]; then
      export ISAAC_RADEON_STORM_SHADOWS="${ISAAC_RADEON_STORM_SHADOWS:-1}"
      export ISAAC_RADEON_STORM_STAGE_LIGHTING="${ISAAC_RADEON_STORM_STAGE_LIGHTING:-1}"
      case ":${LD_PRELOAD:-}:" in
        *":$shadow_shim:"*) ;;
        *) export LD_PRELOAD="$shadow_shim${LD_PRELOAD:+:$LD_PRELOAD}" ;;
      esac
    fi
  fi

  # Default SimulationApp to single-GPU on dGPU+iGPU hosts so an unmapped secondary
  # Ryzen iGPU does not emit `No CUDA device found for graphics device 1` / `CUDA error 101`
  # noise (users can opt out via ISAAC_RADEON_ALLOW_MULTI_GPU=1 or SimulationApp({"multi_gpu": True})).
  if [[ "${ISAAC_RADEON_ALLOW_MULTI_GPU:-0}" != "1" ]]; then
    export ISAAC_RADEON_SINGLE_GPU_DEFAULT="${ISAAC_RADEON_SINGLE_GPU_DEFAULT:-1}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}"
  fi

  # Auto-discover native ROCm PyTorch (Python 3.12) overlay so unmodified
  # `isaac-python` / `./python.sh` scripts run PyTorch GPU kernels natively on
  # AMD Radeon instead of hitting `cudaErrorSymbolNotFound` on Isaac Sim 6.0.1's
  # SASS-only `torch+cu128` bundle (opt out via ISAAC_RADEON_DISABLE_ROCM_TORCH=1).
  if [[ "${ISAAC_RADEON_DISABLE_ROCM_TORCH:-0}" != "1" && -z "${ISAAC_RADEON_ROCM_TORCH_DIR:-}" ]]; then
    local _rt_cand=""
    for _rt_cand in \
      "$root/_deps/rocm-torch" \
      "$root/_deps/isaaclab-venv/lib/python3.12/site-packages" \
      "${VIRTUAL_ENV:+$VIRTUAL_ENV/lib/python3.12/site-packages}"; do
      if [[ -n "$_rt_cand" && -f "$_rt_cand/torch/lib/libtorch_hip.so" && -f "$_rt_cand/torch/_C.cpython-312-x86_64-linux-gnu.so" ]]; then
        export ISAAC_RADEON_ROCM_TORCH_DIR="$_rt_cand"
        break
      fi
    done
  fi

  # Register AMD Radeon Vulkan Ray-Query Hardware Path Tracer Hydra delegate when built.
  local pt_plugin_dir="${ISAAC_RADEON_PT_BUILD_DIR:-$root/build/hd-radeon-pathtracer}/plugin"
  if [[ -f "$pt_plugin_dir/libhdRadeonPathTracer.so" && -f "$pt_plugin_dir/plugInfo.json" ]]; then
    export ISAAC_RADEON_PATHTRACER_PLUGIN_DIR="$pt_plugin_dir"
    case ":${PXR_PLUGINPATH_NAME:-}:" in
      *":$pt_plugin_dir:"*) ;;
      *) export PXR_PLUGINPATH_NAME="$pt_plugin_dir${PXR_PLUGINPATH_NAME:+:$PXR_PLUGINPATH_NAME}" ;;
    esac
  fi
}

isaac_radeon_apply_renderer_mode() {
  # Unified renderer selection shared across ./isaac-sim.sh, ./isaac-sim.newton.sh, and ./python.sh.
  # Arg 1: repo root; Arg 2: explicit flag ("1" for --radeon-pathtracer, "0" for --storm, "" for auto).
  local root="${1:-$(isaac_radeon_resolve_repo_root)}"
  local explicit="${2:-}"
  if [[ -n "$explicit" ]]; then
    export ISAAC_RADEON_PATHTRACER="$explicit"
    if [[ "$explicit" == "0" ]]; then
      unset ISAAC_RADEON_AUTO_PATHTRACER
    fi
  elif [[ -z "${ISAAC_RADEON_PATHTRACER:-}" ]]; then
    local pt_so="${ISAAC_RADEON_PT_BUILD_DIR:-$root/build/hd-radeon-pathtracer}/plugin/libhdRadeonPathTracer.so"
    if [[ -f "$pt_so" ]]; then
      export ISAAC_RADEON_AUTO_PATHTRACER=1
    fi
  fi
}
