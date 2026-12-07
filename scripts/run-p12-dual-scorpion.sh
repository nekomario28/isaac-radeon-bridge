#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-}"
LOG="${2:-results/p12/dual-scorpion.log}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [log]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"

isaac_radeon_select_vulkan_device
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" p12-dual-scorpion
isaac_radeon_timeout_args 240000
isaac_radeon_process_timeout_args 420

UPSTREAM="$ROOT/_deps/dual-scorpion-upstream"
"$ROOT/scripts/prepare-dual-scorpion-upstream.sh" "$UPSTREAM"
PINNED_SHA="$(cat "$UPSTREAM/.isaac-radeon-pinned-sha")"
URDF_DIR="$UPSTREAM/telegrip_teleoperation/URDF/dual_scorpion"
PROXY_DIR="$ROOT/results/p12/proxy"
mkdir -p "$PROXY_DIR" "$(dirname "$LOG")"

python3 "$ROOT/scripts/make-dual-scorpion-proxy-urdf.py" \
  "$URDF_DIR/dual_scorpion_left.urdf" \
  "$PROXY_DIR/dual_scorpion_left.proxy.urdf"
python3 "$ROOT/scripts/make-dual-scorpion-proxy-urdf.py" \
  "$URDF_DIR/dual_scorpion_right.urdf" \
  "$PROXY_DIR/dual_scorpion_right.proxy.urdf"
python3 "$ROOT/scripts/patch-p12-probe-value-snapshots.py"
python3 "$ROOT/scripts/patch-p12-probe-cpp-jointstate-audit.py"

grep -q 'P12_VALUE_SNAPSHOT_COPY' "$ROOT/scripts/probe-p12-dual-scorpion.py" || {
  echo 'P12 value-snapshot patch missing after materialization' >&2
  exit 2
}
grep -q 'P12_CPP_JOINTSTATE_AUDIT' "$ROOT/scripts/probe-p12-dual-scorpion.py" || {
  echo 'P12 C++ JointState audit patch missing after materialization' >&2
  exit 2
}

export DUAL_SCORPION_LEFT_PROXY_URDF="$PROXY_DIR/dual_scorpion_left.proxy.urdf"
export DUAL_SCORPION_RIGHT_PROXY_URDF="$PROXY_DIR/dual_scorpion_right.proxy.urdf"
export DUAL_SCORPION_UPSTREAM_SHA="$PINNED_SHA"
export P12_IMPORT_OUTPUT_DIR="$ROOT/results/p12/imported"
mkdir -p "$P12_IMPORT_OUTPUT_DIR"

KIT="${KIT_BIN:-$ISAAC/kit/kit}"
APP="${ISAAC_APP:-$ISAAC/apps/isaacsim.exp.base.kit}"

{
  echo "PROFILE=p12-dual-scorpion"
  echo "APP=$APP"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "DUAL_SCORPION_UPSTREAM_SHA=$DUAL_SCORPION_UPSTREAM_SHA"
  echo "DUAL_SCORPION_LEFT_PROXY_URDF=$DUAL_SCORPION_LEFT_PROXY_URDF"
  echo "DUAL_SCORPION_RIGHT_PROXY_URDF=$DUAL_SCORPION_RIGHT_PROXY_URDF"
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
  --enable isaacsim.asset.importer.urdf \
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
  --exec "$ROOT/scripts/probe-p12-dual-scorpion.py" \
  2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e

isaac_radeon_runner_footer "$status" "$LOG"
exit "$status"
