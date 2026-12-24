#!/usr/bin/env bash
set -euo pipefail

# The self-hosted runner is persistent. Isaac Sim ships its own Python/runtime
# dependencies, so user-site packages must not shadow bundled modules such as
# NVIDIA Warp. Individual workflows can explicitly override this if needed.
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

# Isaac Sim 6.0.x was validated with omni.warp.core 1.12.x. Newer public
# registry releases can be API-incompatible with Isaac 6 extensions, so keep
# every project Kit launch on the known-compatible extension unless a workflow
# explicitly opts out for a compatibility experiment.
# The 1.12.0 default applies to Isaac Sim 6.0.x only: isaac_radeon_add_ext_folders() replaces a defaulted
# value by the omni.warp.core the tree itself ships on any other release (6.2.0 ships 1.17.0, the version
# Isaac Lab 3.0 needs). An explicit ISAAC_RADEON_WARP_VERSION is always kept.
#
# "Defaulted" is a fact about this shell only, so neither the flag nor a defaulted value is exported:
# a child process decides again from its own environment. Otherwise a child that sets
# ISAAC_RADEON_WARP_VERSION explicitly would inherit DEFAULTED=1 and lose its pin, and a child that sets
# nothing would inherit the parent's default as if it were an explicit choice. An explicit value arrives
# through the environment, keeps its export attribute and so reaches every child.
if [[ -z "${ISAAC_RADEON_WARP_VERSION:-}" ]]; then
  export -n ISAAC_RADEON_WARP_VERSION 2>/dev/null || true
  ISAAC_RADEON_WARP_VERSION="1.12.0"
  ISAAC_RADEON_WARP_VERSION_DEFAULTED=1
else
  ISAAC_RADEON_WARP_VERSION_DEFAULTED=0
fi
export -n ISAAC_RADEON_WARP_VERSION_DEFAULTED

# "6.2" from an Isaac Sim tree's VERSION file ("6.2.0-rc.14+release..."); empty when it cannot be read.
isaac_radeon_isaac_minor_version() {
  local isaac="$1" v=""
  [[ -r "$isaac/VERSION" ]] && v="$(head -n1 "$isaac/VERSION" 2>/dev/null)"
  if [[ "$v" =~ ^([0-9]+)\.([0-9]+) ]]; then
    printf '%s.%s\n' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
  fi
}

# The omni.warp.core version an Isaac Sim tree ships in extscache; empty when there is none. A tree can
# hold more than one (a second version cached from the registry): the highest wins.
isaac_radeon_shipped_warp_version() {
  local isaac="$1" d ver versions=()
  for d in "$isaac"/extscache/omni.warp.core-*; do
    [[ -d "$d" ]] || continue
    ver="${d##*/omni.warp.core-}"; ver="${ver%%+*}"
    [[ "$ver" =~ ^[0-9]+(\.[0-9]+)*$ ]] && versions+=("$ver")
  done
  (( ${#versions[@]} > 0 )) || return 0
  printf '%s\n' "${versions[@]}" | sort -V | tail -n 1
}

isaac_radeon_runner_worker_pid() {
  local pid="$$" args parent
  while [[ "$pid" =~ ^[0-9]+$ ]] && (( pid > 1 )); do
    args="$(ps -ww -p "$pid" -o args= 2>/dev/null || true)"
    if [[ "$args" == *Runner.Worker* ]]; then
      printf '%s\n' "$pid"
      return 0
    fi
    parent="$(ps -p "$pid" -o ppid= 2>/dev/null | tr -d '[:space:]')"
    [[ "$parent" =~ ^[0-9]+$ ]] || break
    [[ "$parent" != "$pid" ]] || break
    pid="$parent"
  done
  return 1
}

isaac_radeon_worker_alive() {
  local pid="$1" args
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  args="$(ps -ww -p "$pid" -o args= 2>/dev/null || true)"
  [[ "$args" == *Runner.Worker* ]]
}

isaac_radeon_acquire_heavy_lock() {
  local purpose="${1:-heavy}"
  local lock_dir="${ISAAC_RADEON_HEAVY_LOCK_DIR:-/tmp/isaac-radeon-heavy.lock}"
  local wait_s="${ISAAC_RADEON_HEAVY_LOCK_WAIT_S:-3600}"
  local poll_s="${ISAAC_RADEON_HEAVY_LOCK_POLL_S:-5}"
  local worker_pid run_id started now owner_pid owner_run owner_purpose

  if ! [[ "$wait_s" =~ ^[0-9]+$ && "$poll_s" =~ ^[0-9]+$ ]]; then
    echo "RUNNER_HEAVY_LOCK=BLOCK invalid_wait_configuration" >&2
    return 79
  fi

  worker_pid="$(isaac_radeon_runner_worker_pid 2>/dev/null || true)"
  run_id="${GITHUB_RUN_ID:-local-$$}"
  started="$(date +%s)"

  while true; do
    if mkdir "$lock_dir" 2>/dev/null; then
      printf '%s\n' "${worker_pid:-0}" > "$lock_dir/worker_pid"
      printf '%s\n' "$run_id" > "$lock_dir/run_id"
      printf '%s\n' "$purpose" > "$lock_dir/purpose"
      printf '%s\n' "$started" > "$lock_dir/acquired_epoch"
      echo "RUNNER_HEAVY_LOCK=ACQUIRED purpose=$purpose run_id=$run_id worker_pid=${worker_pid:-unknown}"
      return 0
    fi

    owner_pid="$(cat "$lock_dir/worker_pid" 2>/dev/null || true)"
    owner_run="$(cat "$lock_dir/run_id" 2>/dev/null || true)"
    owner_purpose="$(cat "$lock_dir/purpose" 2>/dev/null || true)"

    if [[ -n "$worker_pid" && "$owner_pid" == "$worker_pid" && "$owner_run" == "$run_id" ]]; then
      echo "RUNNER_HEAVY_LOCK=REENTER purpose=$purpose run_id=$run_id worker_pid=$worker_pid"
      return 0
    fi

    if ! isaac_radeon_worker_alive "$owner_pid"; then
      echo "RUNNER_HEAVY_LOCK=RECLAIM_STALE owner_run=${owner_run:-unknown} owner_pid=${owner_pid:-unknown}"
      rm -rf "$lock_dir"
      continue
    fi

    now="$(date +%s)"
    if (( now - started >= wait_s )); then
      echo "RUNNER_HEAVY_LOCK=BLOCK timeout owner_run=${owner_run:-unknown} owner_pid=$owner_pid owner_purpose=${owner_purpose:-unknown}" >&2
      return 79
    fi

    echo "RUNNER_HEAVY_LOCK=WAIT owner_run=${owner_run:-unknown} owner_pid=$owner_pid owner_purpose=${owner_purpose:-unknown}"
    sleep "$poll_s"
  done
}

isaac_radeon_has_pci_id() {
  local pci_id="${1,,}"
  command -v lspci >/dev/null 2>&1 || return 1
  # Do not use a producer | grep -q pipeline here under `set -o pipefail`.
  # grep may exit as soon as it finds the match, giving the producer SIGPIPE
  # and turning a successful match into a false negative.
  local devices
  devices="$(lspci -nn 2>/dev/null)" || return 1
  grep -Fqi "[$pci_id]" <<< "$devices"
}

isaac_radeon_classify_pci_device() {
  local dev_hex="${1,,}"
  dev_hex="${dev_hex#1002:}"
  dev_hex="${dev_hex#0x}"
  # Format: TIER|ARCH|GFX|HSA_OVERRIDE|LABEL
  # TIER: 1=discrete RDNA4/3/2, 2=RDNA3.5/3 APU (use if no dGPU), 3=basic iGPU
  case "$dev_hex" in
    7551)
      echo "1|RDNA4|gfx1201||Radeon AI PRO R9700 (32 GB, Navi 48)" ;;
    7550|7552)
      echo "1|RDNA4|gfx1201||RX 9070 / 9070 XT / 9070 GRE (Navi 48)" ;;
    7590)
      echo "1|RDNA4|gfx1200||RX 9060 / 9060 XT (Navi 44)" ;;
    744c|7448|745e)
      echo "1|RDNA3|gfx1100||RX 7900 / W7900" ;;
    747e|7470|7479)
      echo "1|RDNA3|gfx1101||RX 7800/7700 XT" ;;
    7480|7483|7489)
      echo "1|RDNA3|gfx1102||RX 7600 / W7600" ;;
    73af|73bf|73a5|73a3)
      echo "1|RDNA2|gfx1030||RX 6800/6900/6950 XT" ;;
    73df|73da|73db|73dc|73dd|73de)
      echo "1|RDNA2|gfx1031|10.3.0|RX 6700/6750 XT" ;;
    73ef|73ff|73e3)
      echo "1|RDNA2|gfx1032|10.3.0|RX 6600/6650 XT" ;;
    1586)
      echo "2|RDNA3.5|gfx1151||Radeon 8060S / Strix Halo" ;;
    150e)
      echo "2|RDNA3.5|gfx1150||Radeon 890M / Strix Point" ;;
    1114)
      echo "2|RDNA3.5|gfx1152||Radeon 860M/840M / Krackan Point" ;;
    15bf|15c8)
      echo "2|RDNA3_APU|gfx1103|11.0.0|Radeon 780M/760M APU" ;;
    13c0|164e|1681|1638)
      echo "3|RDNA2_IGPU|gfx1036||Ryzen integrated GPU" ;;
    *)
      echo "9|AMD_UNKNOWN|unknown||AMD GPU 1002:${dev_hex}" ;;
  esac
}

isaac_radeon_detect_best_amd_gpu() {
  command -v lspci >/dev/null 2>&1 || return 1
  local devices
  devices="$(lspci -nn 2>/dev/null)" || return 1
  local best_tier=99 best_id="" best_info=""
  local line dev_id info tier
  while IFS= read -r line; do
    # Match display/VGA/3D controllers with AMD vendor ID 1002:xxxx
    [[ "${line,,}" == *"[1002:"* ]] || continue
    case "${line,,}" in
      *vga*|*display*|*3d\ controller*|*\[0300\]*|*\[0380\]*|*\[0302\]*) ;;
      *) continue ;;
    esac
    if [[ "$line" =~ \[1002:([0-9a-fA-F]{4})\] ]]; then
      dev_id="${BASH_REMATCH[1],,}"
      info="$(isaac_radeon_classify_pci_device "$dev_id")"
      tier="${info%%|*}"
      if (( tier < best_tier )); then
        best_tier="$tier"
        best_id="$dev_id"
        best_info="$info"
      fi
    fi
  done <<< "$devices"
  if [[ -n "$best_id" && "$best_tier" -le 2 ]]; then
    printf '1002:%s|%s\n' "$best_id" "$best_info"
    return 0
  fi
  return 1
}

isaac_radeon_detect_hip_dgpu_index() {
  # Detect the 0-based HIP/ROCm GPU index corresponding to the discrete AMD Radeon GPU
  # by scanning KFD topology GPU nodes (simd_count > 0) in node order. On Ryzen APU +
  # Radeon dGPU hosts where the iGPU enumerates before the dGPU, hardcoding 0 selects
  # the iGPU instead of the dGPU.
  local kfd_dir="${ISAAC_RADEON_KFD_NODES_DIR:-/sys/class/kfd/kfd/topology/nodes}"
  if [[ ! -d "$kfd_dir" ]]; then
    printf '0\n'
    return 0
  fi
  local target_pci="${ISAAC_RADEON_VK_DEVICE:-${MESA_VK_DEVICE_SELECT:-}}"
  target_pci="${target_pci%!}"
  local target_dev_hex=""
  if [[ "${target_pci,,}" =~ ^1002:([0-9a-f]{4})$ ]]; then
    target_dev_hex="${BASH_REMATCH[1]}"
  fi

  local hip_idx=0 best_idx="" best_tier=99 best_simds=-1
  local node_name props simds vendor dev_dec dev_hex info tier
  while IFS= read -r node_name; do
    [[ "$node_name" =~ ^[0-9]+$ ]] || continue
    props="$kfd_dir/$node_name/properties"
    [[ -r "$props" ]] || continue
    simds="$(awk '$1 == "simd_count" { print $2; exit }' "$props" 2>/dev/null || echo 0)"
    [[ "$simds" =~ ^[0-9]+$ ]] || simds=0
    (( simds > 0 )) || continue

    vendor="$(awk '$1 == "vendor_id" { print $2; exit }' "$props" 2>/dev/null || echo 0)"
    dev_dec="$(awk '$1 == "device_id" { print $2; exit }' "$props" 2>/dev/null || echo 0)"
    if [[ "$vendor" == "4098" && "$dev_dec" =~ ^[0-9]+$ ]]; then
      printf -v dev_hex '%04x' "$dev_dec"
      if [[ -n "$target_dev_hex" && "$dev_hex" == "$target_dev_hex" ]]; then
        printf '%s\n' "$hip_idx"
        return 0
      fi
      info="$(isaac_radeon_classify_pci_device "$dev_hex")"
      tier="${info%%|*}"
      if (( tier < best_tier || (tier == best_tier && simds > best_simds) )); then
        best_tier="$tier"
        best_simds="$simds"
        best_idx="$hip_idx"
      fi
    fi
    (( hip_idx += 1 ))
  done < <(ls -1 "$kfd_dir" 2>/dev/null | sort -n)

  printf '%s\n' "${best_idx:-0}"
}

isaac_radeon_apply_rocm_arch_overrides() {
  local pci_id="${ISAAC_RADEON_VK_DEVICE:-${MESA_VK_DEVICE_SELECT:-}}"
  pci_id="${pci_id%!}"
  if [[ -z "$pci_id" ]]; then
    local detected
    detected="$(isaac_radeon_detect_best_amd_gpu 2>/dev/null || true)"
    pci_id="${detected%%|*}"
  fi
  [[ "$pci_id" =~ ^1002:([0-9a-fA-F]{4})$ ]] || return 0
  local info tier arch gfx override
  info="$(isaac_radeon_classify_pci_device "${BASH_REMATCH[1]}")"
  IFS='|' read -r tier arch gfx override _ <<< "$info"
  export ISAAC_RADEON_GPU_TIER="$tier"
  export ISAAC_RADEON_GPU_ARCH="$arch"
  export ISAAC_RADEON_GPU_GFX="$gfx"
  if [[ "${ISAAC_RADEON_NO_AUTO_HSA_OVERRIDE:-0}" != "1" && -z "${HSA_OVERRIDE_GFX_VERSION:-}" && -n "$override" ]]; then
    export HSA_OVERRIDE_GFX_VERSION="$override"
    echo "HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION} (auto-configured for ${pci_id})"
  fi
  if [[ -z "${ISAAC_RADEON_PT_RENDER_SCALE:-}" ]]; then
    case "$tier" in
      2) export ISAAC_RADEON_PT_RENDER_SCALE="0.75" ;;
      3) export ISAAC_RADEON_PT_RENDER_SCALE="0.50" ;;
      *) ;;
    esac
  fi
}

isaac_radeon_select_vulkan_device() {
  if [[ -n "${ISAAC_RADEON_VK_DEVICE:-}" ]]; then
    local value="${ISAAC_RADEON_VK_DEVICE}"
    [[ "$value" == *"!" ]] || value="${value}!"
    export MESA_VK_DEVICE_SELECT="$value"
    echo "MESA_VK_DEVICE_SELECT=${MESA_VK_DEVICE_SELECT} (ISAAC_RADEON_VK_DEVICE)"
    return 0
  fi

  if [[ "${MESA_VK_DEVICE_SELECT:-}" =~ ^1002:747e!?$ ]] \
      && ! isaac_radeon_has_pci_id "1002:747e" \
      && [[ "${ISAAC_RADEON_KEEP_MESA_DEVICE_SELECT:-0}" != "1" ]]; then
    echo "Clearing stale MESA_VK_DEVICE_SELECT=${MESA_VK_DEVICE_SELECT} (RX 7800 XT not detected)"
    unset MESA_VK_DEVICE_SELECT
  fi

  if [[ -n "${MESA_VK_DEVICE_SELECT:-}" ]]; then
    echo "MESA_VK_DEVICE_SELECT=${MESA_VK_DEVICE_SELECT} (inherited)"
    return 0
  fi

  local detected pci_id tier arch gfx override label
  detected="$(isaac_radeon_detect_best_amd_gpu 2>/dev/null || true)"
  if [[ -n "$detected" ]]; then
    IFS='|' read -r pci_id tier arch gfx override label <<< "$detected"
    export MESA_VK_DEVICE_SELECT="${pci_id}!"
    echo "MESA_VK_DEVICE_SELECT=${MESA_VK_DEVICE_SELECT} (auto-detected ${label} [${arch}/${gfx}])"
  else
    echo "MESA_VK_DEVICE_SELECT=<unset> (no discrete/APU AMD Radeon GPU detected)"
  fi
}

isaac_radeon_add_ext_folders() {
  local isaac="$1"
  ISAAC_RADEON_EXT_ARGS=()
  local p
  for p in \
    "$isaac/exts" \
    "$isaac/extscache" \
    "$isaac/extsDeprecated" \
    "$isaac/extsUser" \
    "$isaac/kit/exts" \
    "$isaac/kit/extscore"
  do
    if [[ -d "$p" ]]; then
      ISAAC_RADEON_EXT_ARGS+=(--ext-folder "$p")
    fi
  done

  local isaac_minor shipped_warp
  isaac_minor="$(isaac_radeon_isaac_minor_version "$isaac")"
  if [[ "${ISAAC_RADEON_WARP_VERSION_DEFAULTED:-0}" == "1" && -n "$isaac_minor" && "$isaac_minor" != "6.0" ]]; then
    shipped_warp="$(isaac_radeon_shipped_warp_version "$isaac")"
    if [[ -n "$shipped_warp" ]]; then
      ISAAC_RADEON_WARP_VERSION="$shipped_warp"   # still a default: not exported, see the top of this file
    fi
  fi
  if [[ "${ISAAC_RADEON_DISABLE_WARP_PIN:-0}" != "1" ]]; then
    ISAAC_RADEON_EXT_ARGS+=(--enable "omni.warp.core-${ISAAC_RADEON_WARP_VERSION}")
  fi

  # Isaac Sim has an Isaac-specific extension registry in addition to Kit's
  # default/sdk registries, one per release line (isaacsim/prod/6.0, 6.2, ...).
  # It is the endpoint of the official repo_precache_exts configuration. Keep
  # it in the common Kit launch contract so an evicted Isaac-only package can
  # resolve normally. The release line comes from the tree's VERSION file.
  if [[ "${ISAAC_RADEON_DISABLE_ISAAC_REGISTRY:-0}" != "1" ]]; then
    local registry_line="${isaac_minor:-6.0}"
    ISAAC_RADEON_EXT_ARGS+=(
      --/app/extensions/registryEnabled=1
      "--/exts/omni.kit.registry.nucleus/registries/2/name=isaacsim/prod/${registry_line}"
      "--/exts/omni.kit.registry.nucleus/registries/2/url=https://ovextensionsprod.blob.core.windows.net/exts/isaacsim/prod/${registry_line}/shared"
    )
  fi
}

isaac_radeon_isolated_user_config() {
  local root="$1"
  local profile="${2:-probe}"
  local safe="${profile//[^A-Za-z0-9_.-]/_}"
  local runtime_root="${ISAAC_RADEON_RUNTIME_ROOT:-$root/.runtime}"
  mkdir -p "$runtime_root"
  ISAAC_RADEON_USER_ARGS=(
    --reset-user
    "--/app/userConfigPath=$runtime_root/${safe}-user.config.json"
  )
}

isaac_radeon_log_host_gpu() {
  echo "=== host GPU snapshot ==="
  if command -v lspci >/dev/null 2>&1; then
    lspci -nn 2>/dev/null | grep -Ei 'VGA|3D|Display' || true
  fi
  if command -v vulkaninfo >/dev/null 2>&1; then
    vulkaninfo --summary 2>/dev/null | sed -n '1,140p' || true
  fi
}

isaac_radeon_timeout_args() {
  local default_ms="${1:-90000}"
  local timeout_ms="${ISAAC_RADEON_TIMEOUT_MS:-$default_ms}"
  if ! [[ "$timeout_ms" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "Invalid ISAAC_RADEON_TIMEOUT_MS=$timeout_ms" >&2
    return 2
  fi
  ISAAC_RADEON_TIMEOUT_ARGS=("--/app/quitAfterMs=$timeout_ms")
}

isaac_radeon_runner_footer() {
  local status="$1"
  local log="$2"
  echo "RUNNER_EXIT_CODE=$status" | tee -a "$log"
}

isaac_radeon_process_timeout_args() {
  local default_s="${1:-240}"
  local timeout_s="${ISAAC_RADEON_PROCESS_TIMEOUT_S:-$default_s}"
  if ! [[ "$timeout_s" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "Invalid ISAAC_RADEON_PROCESS_TIMEOUT_S=$timeout_s" >&2
    return 2
  fi
  ISAAC_RADEON_PROCESS_TIMEOUT_CMD=()
  if command -v timeout >/dev/null 2>&1; then
    # Headless CI does not need --foreground. Let GNU timeout own a separate
    # process group so TERM/KILL reaches any Kit subprocesses as well, avoiding
    # stale probe processes on the persistent self-hosted runner.
    ISAAC_RADEON_PROCESS_TIMEOUT_CMD=(
      timeout --signal=TERM --kill-after=10s "${timeout_s}s"
    )
  fi
}
