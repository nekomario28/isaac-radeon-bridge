#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
LOG="${2:-results/p11/storm-visual-fidelity.log}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [log]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device
isaac_radeon_add_ext_folders "$ISAAC"
PROFILE="${ISAAC_RADEON_P11_VISUAL_PROFILE:-p11-storm-visual-fidelity}"
PROBE="${ISAAC_RADEON_P11_VISUAL_PROBE:-$ROOT/scripts/p11-probe-storm-visual-fidelity.py}"
isaac_radeon_isolated_user_config "$ROOT" "$PROFILE"
isaac_radeon_timeout_args 90000
isaac_radeon_process_timeout_args 240

[[ -f "$PROBE" ]] || { echo "P11_VISUAL_ERROR=probe_missing:$PROBE" >&2; exit 2; }
mkdir -p "$(dirname "$LOG")"
CAPTURE="${ISAAC_RADEON_CAPTURE_PATH:-${LOG%.log}.png}"
export ISAAC_RADEON_CAPTURE_PATH="$CAPTURE"

UI_SHIM_DIR="$ROOT/.runtime/p11-visual-ui-shim"
mkdir -p "$UI_SHIM_DIR"
chmod +x "$ROOT/scripts/zenity-noninteractive.sh"
ln -sf "$ROOT/scripts/zenity-noninteractive.sh" "$UI_SHIM_DIR/zenity"
export PATH="$UI_SHIM_DIR:$PATH"

{
  echo "PROFILE=$PROFILE"
  echo "APP=$ROOT/apps/isaac.radeon.storm.window.kit"
  echo "P11_VISUAL_PROBE=$PROBE"
  echo "CAPTURE=$CAPTURE"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "P11_NONINTERACTIVE_ZENITY=ENABLED"
  isaac_radeon_log_host_gpu
} | tee "$LOG"

python3 -m py_compile "$PROBE" >> "$LOG" 2>&1 || {
  echo "P11_VISUAL_ERROR=probe_python_compile_failed" | tee -a "$LOG"
  exit 3
}

set +e
"${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}" "$ISAAC/kit/kit" "$ROOT/apps/isaac.radeon.storm.window.kit" \
  "${ISAAC_RADEON_USER_ARGS[@]}" \
  "${ISAAC_RADEON_TIMEOUT_ARGS[@]}" \
  --vulkan \
  "${ISAAC_RADEON_EXT_ARGS[@]}" \
  --exec "$PROBE" \
  2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e
isaac_radeon_runner_footer "$status" "$LOG"
exit "$status"
