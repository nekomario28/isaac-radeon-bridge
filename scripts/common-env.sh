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
export ISAAC_RADEON_WARP_VERSION="${ISAAC_RADEON_WARP_VERSION:-1.12.0}"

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

  if isaac_radeon_has_pci_id "1002:747e"; then
    export MESA_VK_DEVICE_SELECT="1002:747e!"
    echo "MESA_VK_DEVICE_SELECT=${MESA_VK_DEVICE_SELECT} (auto-detected RX 7800 XT)"
  else
    echo "MESA_VK_DEVICE_SELECT=<unset> (RX 7800 XT not detected)"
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

  if [[ "${ISAAC_RADEON_DISABLE_WARP_PIN:-0}" != "1" ]]; then
    ISAAC_RADEON_EXT_ARGS+=(--enable "omni.warp.core-${ISAAC_RADEON_WARP_VERSION}")
  fi

  # Isaac Sim 6.0.x has an Isaac-specific extension registry in addition to
  # Kit's default/sdk registries. This is the endpoint used by the official
  # IsaacSim 6.0 repo_precache_exts configuration. Keep it in the common Kit
  # launch contract so an evicted Isaac-only package can resolve normally.
  if [[ "${ISAAC_RADEON_DISABLE_ISAAC_REGISTRY:-0}" != "1" ]]; then
    ISAAC_RADEON_EXT_ARGS+=(
      --/app/extensions/registryEnabled=1
      --/exts/omni.kit.registry.nucleus/registries/2/name=isaacsim/prod/6.0
      --/exts/omni.kit.registry.nucleus/registries/2/url=https://ovextensionsprod.blob.core.windows.net/exts/isaacsim/prod/6.0/shared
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
