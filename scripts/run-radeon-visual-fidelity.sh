#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC="${1:-${ISAAC_ROOT:-$HOME/isaacsim}}"
OUT_DIR="${2:-${ISAAC_RADEON_VISUAL_DIR:-$ROOT/.runtime/radeon-visual-fidelity}}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 [/path/to/isaac-sim] [output-dir]" >&2; exit 2; }

SHIM_SO="$("$ROOT/scripts/ensure-pxr-storm-shadow-shim.sh")"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" radeon-visual-fidelity
isaac_radeon_timeout_args 90000
isaac_radeon_process_timeout_args 150

UI_SHIM_DIR="$ROOT/.runtime/radeon-visual-fidelity-ui-shim"
mkdir -p "$UI_SHIM_DIR" "$OUT_DIR"
cp "$ROOT/scripts/zenity-noninteractive.sh" "$UI_SHIM_DIR/zenity"
chmod +x "$UI_SHIM_DIR/zenity"
export PATH="$UI_SHIM_DIR:$PATH"

export PYTHONDONTWRITEBYTECODE=1
export ISAAC_RADEON_STORM_SHADOWS=1
export ISAAC_RADEON_STORM_STAGE_LIGHTING=1
export ISAAC_RADEON_VISUAL_DIR="$OUT_DIR"
export LD_PRELOAD="$SHIM_SO${LD_PRELOAD:+:$LD_PRELOAD}"

exec "${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}" "$ISAAC/kit/kit" "$ROOT/apps/isaac.radeon.storm.window.kit" \
  "${ISAAC_RADEON_USER_ARGS[@]}" \
  "${ISAAC_RADEON_TIMEOUT_ARGS[@]}" \
  --/rtx/useViewLightingMode=false \
  --/persistent/app/hydra/delegates/common/omniGlobalLightAdjustment=1.0 \
  --/app/renderer/resolution/width=1280 \
  --/app/renderer/resolution/height=720 \
  --vulkan --no-window \
  "${ISAAC_RADEON_EXT_ARGS[@]}" \
  --exec "$ROOT/scripts/probe-radeon-visual-fidelity.py"
