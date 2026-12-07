#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-}"
LOG="${2:-results/p10/base-compat.log}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [log]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"

isaac_radeon_select_vulkan_device
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" p10-base-compat
isaac_radeon_timeout_args 180000
isaac_radeon_process_timeout_args 360

KIT="${KIT_BIN:-$ISAAC/kit/kit}"
APP="${ISAAC_APP:-$ISAAC/apps/isaacsim.exp.base.kit}"
mkdir -p "$(dirname "$LOG")"

{
  echo "PROFILE=p10-base-compat"
  echo "APP=$APP"
  isaac_radeon_log_host_gpu
} | tee "$LOG"

set +e
"${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}" "$KIT" "$APP" \
  "${ISAAC_RADEON_EXT_ARGS[@]}" \
  --ext-folder "$ROOT/extensions" \
  "${ISAAC_RADEON_USER_ARGS[@]}" \
  "${ISAAC_RADEON_TIMEOUT_ARGS[@]}" \
  --vulkan \
  --enable omni.kit.compatibility_mode \
  --enable omni.hydra.pxr \
  --enable omni.kit.viewport.pxr \
  --enable isaac.radeon.primdata.cpu \
  --/persistent/exts/omni.kit.compatibility_mode/forceCompatibilityMode=true \
  --/exts/omni.kit.compatibility_mode/stormOnly=true \
  --/exts/omni.kit.compatibility_mode/enableRendererCompatibilityMode=true \
  --/exts/omni.kit.compatibility_mode/disableRaytracing=true \
  --/exts/isaacsim.core.experimental.prims/prim_data_reader_provider_extension=isaac.radeon.primdata.cpu \
  --/renderer/enabled=pxr \
  --/renderer/multiGpu/enabled=false \
  --/rtx/hydra/supportMultiTickRate=false \
  --/pxr/rendermode=HdStormRendererPlugin \
  --exec "$ROOT/scripts/probe-p10-base-compat.py" \
  2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e

isaac_radeon_runner_footer "$status" "$LOG"
exit "$status"
