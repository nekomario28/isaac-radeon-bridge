#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/_deps/nvidia-omniverse-physx}"
# Official NVIDIA release table maps this exact release line to Isaac Sim 6.0.0.
# It matches the Kit/PhysX 110.1 ABI used by the installed Isaac Sim 6.0.1.
COMMIT="517a0073715120e114ee055b63b26c95e00d9039"
TAG="110.1-omni-and-physx-5.9.0"
URL="https://github.com/NVIDIA-Omniverse/PhysX.git"

if [[ ! -d "$DEST/.git" ]]; then
  rm -rf "$DEST"
  git clone --filter=blob:none --no-checkout "$URL" "$DEST"
else
  ORIGIN="$(git -C "$DEST" remote get-url origin 2>/dev/null || true)"
  case "$ORIGIN" in
    https://github.com/NVIDIA-Omniverse/PhysX.git|https://github.com/NVIDIA-Omniverse/PhysX|git@github.com:NVIDIA-Omniverse/PhysX.git|ssh://git@github.com/NVIDIA-Omniverse/PhysX.git) ;;
    *) echo "refusing unexpected existing origin: ${ORIGIN:-<missing>}" >&2; exit 6 ;;
  esac
fi

git -C "$DEST" sparse-checkout init --cone
git -C "$DEST" sparse-checkout set \
  omni/ovruntime/include/omni/physx \
  omni/ovruntime/include/omni/physics/tensors \
  LICENSE.md
git -C "$DEST" fetch --depth=1 origin "$COMMIT"
git -C "$DEST" checkout --detach "$COMMIT"

ACTUAL="$(git -C "$DEST" rev-parse HEAD)"
[[ "$ACTUAL" == "$COMMIT" ]] || { echo "pinned PhysX SDK HEAD mismatch: $ACTUAL" >&2; exit 7; }
DIRTY="$(git -C "$DEST" status --porcelain --untracked-files=all)"
[[ -z "$DIRTY" ]] || {
  echo "pinned PhysX SDK worktree is dirty; remove/recreate $DEST" >&2
  printf '%s\n' "$DIRTY" >&2
  exit 8
}

HEADER="$DEST/omni/ovruntime/include/omni/physx/IPhysxSimulation.h"
CONTACT_HEADER="$DEST/omni/ovruntime/include/omni/physx/ContactEvent.h"
TENSOR_API="$DEST/omni/ovruntime/include/omni/physics/tensors/TensorApi.h"
SIM_VIEW="$DEST/omni/ovruntime/include/omni/physics/tensors/ISimulationView.h"
ART_VIEW="$DEST/omni/ovruntime/include/omni/physics/tensors/IArticulationView.h"
TENSOR_DESC="$DEST/omni/ovruntime/include/omni/physics/tensors/TensorDesc.h"

[[ -f "$HEADER" ]] || { echo "missing pinned PhysX interface header: $HEADER" >&2; exit 4; }
[[ -f "$CONTACT_HEADER" ]] || { echo "missing pinned PhysX contact header: $CONTACT_HEADER" >&2; exit 5; }
[[ -f "$TENSOR_API" && -f "$SIM_VIEW" && -f "$ART_VIEW" && -f "$TENSOR_DESC" ]] || {
  echo "missing pinned PhysX tensor headers under: $DEST/omni/ovruntime/include/omni/physics/tensors" >&2
  exit 11
}

grep -q 'CARB_PLUGIN_INTERFACE("omni::physx::IPhysxSimulation", 5, 0)' "$HEADER" || {
  echo "pinned PhysX interface is not IPhysxSimulation v5.0" >&2
  exit 9
}
grep -q 'getFullContactReport' "$HEADER" || {
  echo "pinned PhysX interface lacks getFullContactReport" >&2
  exit 10
}
grep -q 'CARB_PLUGIN_INTERFACE("omni::physics::tensors::TensorApi", 0, 1)' "$TENSOR_API" || {
  echo "pinned TensorApi is not v0.1" >&2
  exit 12
}
grep -q 'createArticulationView' "$SIM_VIEW" || {
  echo "pinned ISimulationView lacks createArticulationView" >&2
  exit 13
}
grep -q 'getDofPositions' "$ART_VIEW" || {
  echo "pinned IArticulationView lacks DOF position getter" >&2
  exit 14
}

echo "PHYSX_SDK_ROOT=$DEST"
echo "PHYSX_SDK_RELEASE=$TAG"
echo "PHYSX_SDK_COMMIT=$ACTUAL"
echo "PHYSX_SDK_INCLUDE=$DEST/omni/ovruntime/include"
