#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/_deps/isaacsim-source-6.0.1}"
COMMIT="987015050efebfd0cd5d3736ae47fffe5adee308"
URL="https://github.com/isaac-sim/IsaacSim.git"

if [[ ! -d "$DEST/.git" ]]; then
  rm -rf "$DEST"
  git clone --filter=blob:none --no-checkout "$URL" "$DEST"
else
  ORIGIN="$(git -C "$DEST" remote get-url origin 2>/dev/null || true)"
  case "$ORIGIN" in
    https://github.com/isaac-sim/IsaacSim.git|https://github.com/isaac-sim/IsaacSim|git@github.com:isaac-sim/IsaacSim.git|ssh://git@github.com/isaac-sim/IsaacSim.git) ;;
    *) echo "refusing unexpected existing origin: ${ORIGIN:-<missing>}" >&2; exit 6 ;;
  esac
fi

git -C "$DEST" sparse-checkout init --cone
git -C "$DEST" sparse-checkout set \
  source/extensions/isaacsim.core.experimental.prims/include \
  source/extensions/isaacsim.core.experimental.prims/python/impl \
  source/extensions/isaacsim.core.includes/include \
  source/extensions/isaacsim.core.simulation_manager/include \
  source/extensions/isaacsim.robot.schema/include \
  source/extensions/isaacsim.sensors.experimental.physics
git -C "$DEST" fetch --depth=1 origin "$COMMIT"
git -C "$DEST" checkout --detach "$COMMIT"

ACTUAL="$(git -C "$DEST" rev-parse HEAD)"
[[ "$ACTUAL" == "$COMMIT" ]] || { echo "pinned source HEAD mismatch: $ACTUAL" >&2; exit 7; }
DIRTY="$(git -C "$DEST" status --porcelain --untracked-files=all)"
[[ -z "$DIRTY" ]] || {
  echo "pinned source worktree is dirty; remove/recreate $DEST" >&2
  printf '%s\n' "$DIRTY" >&2
  exit 8
}

HEADER="$DEST/source/extensions/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims/IPrimDataReader.h"
SENSOR_PLUGIN="$DEST/source/extensions/isaacsim.sensors.experimental.physics/plugins/isaacsim.sensors.experimental.physics/RaycastSensorImpl.cpp"
[[ -f "$HEADER" ]] || { echo "missing pinned header: $HEADER" >&2; exit 4; }
[[ -f "$SENSOR_PLUGIN" ]] || { echo "missing pinned sensor source: $SENSOR_PLUGIN" >&2; exit 5; }

echo "ISAAC_SOURCE_ROOT=$DEST"
echo "ISAAC_SOURCE_COMMIT=$ACTUAL"
