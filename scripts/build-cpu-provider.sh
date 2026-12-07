#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
USD_DEV="${2:-}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim /path/to/usd-release" >&2; exit 2; }
[[ -d "$USD_DEV/include/pxr" ]] || {
  echo "USD dev root must contain include/pxr: $USD_DEV" >&2
  exit 2
}
ISAAC="$(cd "$ISAAC" && pwd -P)"
USD_DEV="$(cd "$USD_DEV" && pwd -P)"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_acquire_heavy_lock cpu-provider-build

SOURCE_TEMPLATE="$ROOT/extensions/isaac.radeon.primdata.cpu"
BUILD="$ROOT/build/cpu-primdata-provider"
PLUGIN="$SOURCE_TEMPLATE/bin/libisaac.radeon.primdata.cpu.plugin.so"
PHYSX_SDK_ROOT="${PHYSX_SDK_ROOT:-$ROOT/_deps/nvidia-omniverse-physx}"

# Materialize the historical compatibility patches in a throw-away source
# tree. A normal provider build must not rewrite tracked C++/CMake files.
MATERIALIZED_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/isaac-radeon-provider.XXXXXX")"
cleanup_materialized_provider() {
  rm -rf "$MATERIALIZED_ROOT"
}
trap cleanup_materialized_provider EXIT

mkdir -p "$MATERIALIZED_ROOT/extensions" "$MATERIALIZED_ROOT/scripts" "$MATERIALIZED_ROOT/cmake"
cp -a "$SOURCE_TEMPLATE" "$MATERIALIZED_ROOT/extensions/"
cp "$ROOT/cmake/IsaacUsdRuntime.cmake" "$MATERIALIZED_ROOT/cmake/"
for helper in \
  repair-provider-v21.py \
  patch-provider-contact.py \
  patch-provider-articulation.py \
  patch-provider-articulation-after-contact.py \
  patch-provider-articulation-stable-buffers.py \
  patch-provider-p12-state-trace.py \
  patch-provider-jointstate-audit-build.py
do
  cp "$ROOT/scripts/$helper" "$MATERIALIZED_ROOT/scripts/$helper"
done

SRC="$MATERIALIZED_ROOT/extensions/isaac.radeon.primdata.cpu"
MATERIALIZED_PLUGIN="$SRC/bin/libisaac.radeon.primdata.cpu.plugin.so"
rm -f "$MATERIALIZED_PLUGIN"

python3 "$MATERIALIZED_ROOT/scripts/repair-provider-v21.py"
python3 "$MATERIALIZED_ROOT/scripts/patch-provider-contact.py"
python3 "$MATERIALIZED_ROOT/scripts/patch-provider-articulation-after-contact.py"
python3 "$MATERIALIZED_ROOT/scripts/patch-provider-articulation-stable-buffers.py"
python3 "$MATERIALIZED_ROOT/scripts/patch-provider-p12-state-trace.py"
python3 "$MATERIALIZED_ROOT/scripts/patch-provider-jointstate-audit-build.py"

# P7/P8 use NVIDIA's official 110.1 / PhysX 5.9 release headers, matching the
# Kit/PhysX ABI used by Isaac Sim 6.0.x. P8 additionally requires TensorApi 0.1.
if [[ ! -f "$PHYSX_SDK_ROOT/omni/ovruntime/include/omni/physx/IPhysxSimulation.h" || \
      ! -f "$PHYSX_SDK_ROOT/omni/ovruntime/include/omni/physics/tensors/TensorApi.h" ]]; then
  "$ROOT/scripts/prepare-physx-sdk.sh" "$PHYSX_SDK_ROOT"
fi
[[ -f "$PHYSX_SDK_ROOT/omni/ovruntime/include/omni/physx/ContactEvent.h" ]] || {
  echo "Pinned PhysX 110.1 contact headers missing under: $PHYSX_SDK_ROOT" >&2
  exit 2
}
[[ -f "$PHYSX_SDK_ROOT/omni/ovruntime/include/omni/physics/tensors/IArticulationView.h" ]] || {
  echo "Pinned PhysX 110.1 tensor headers missing under: $PHYSX_SDK_ROOT" >&2
  exit 2
}

grep -q 'CARB_PLUGIN_INTERFACE("omni::physx::IPhysxSimulation", 5, 0)' \
  "$PHYSX_SDK_ROOT/omni/ovruntime/include/omni/physx/IPhysxSimulation.h" || {
  echo "Pinned PhysX header does not declare IPhysxSimulation v5.0" >&2
  exit 2
}
grep -q 'CARB_PLUGIN_INTERFACE("omni::physics::tensors::TensorApi", 0, 1)' \
  "$PHYSX_SDK_ROOT/omni/ovruntime/include/omni/physics/tensors/TensorApi.h" || {
  echo "Pinned PhysX header does not declare TensorApi v0.1" >&2
  exit 2
}

python3 - "$SRC/src/cpuPrimDataProvider.cpp" <<'PY_PROVIDER_SOURCE_GUARD'
from pathlib import Path
import sys
p = Path(sys.argv[1])
text = p.read_text(encoding="utf-8")
text.encode("ascii")
for bad in ("retur ok;", "cr[1]", "cÆ[2]", "cV[", "dwh="):
    if bad in text:
        raise SystemExit(f"provider source corruption remains: {bad!r}")
for required in (
    "return ok;",
    "pw[1] * cv[1]",
    "cv[2] * pw[2]",
    "double dx = -cv[0]",
    "double dy = -cv[0]",
    "double dz = -cv[0]",
    "P7_CONTACT_PROVIDER_ENABLED",
    "#include <omni/physx/IPhysxSimulation.h>",
    "getFullContactReport",
    "getCachedInterface<omni::physx::IPhysxSimulation>",
    "P8_ARTICULATION_PROVIDER_ENABLED",
    "P12_STABLE_ARTICULATION_BUFFERS",
    "#include <omni/physics/tensors/TensorApi.h>",
    "getCachedInterface<omni::physics::tensors::TensorApi>",
    "createSimulationView",
    "class CpuArticulationDataView",
    "getDofProjectedJointForces",
):
    if required not in text:
        raise SystemExit(f"provider source missing required token: {required!r}")
if "P7_PHYSX_INTERFACE_DESC_ACQUIRE" in text:
    raise SystemExit("obsolete descriptor workaround remains in provider source")
if "dw /= qn;" not in text and "dw = dw / qn;" not in text:
    raise SystemExit("provider source is missing quaternion normalization for dw")
print("CPU_PROVIDER_SOURCE_GUARD=PASS")
PY_PROVIDER_SOURCE_GUARD

[[ -f "$SRC/src/jointStateAudit.cpp" ]] || {
  echo "P12 JointState audit source missing" >&2
  exit 2
}
grep -q 'P12_JOINTSTATE_AUDIT_BUILD' "$SRC/CMakeLists.txt" || {
  echo "P12 JointState audit CMake patch missing" >&2
  exit 2
}

cmake_args=(
  -S "$SRC"
  -B "$BUILD"
  "-DISAAC_ROOT=$ISAAC"
  "-DUSD_DEV_ROOT=$USD_DEV"
  "-DPHYSX_SDK_ROOT=$PHYSX_SDK_ROOT"
)

if [[ -n "${ISAAC_SOURCE_ROOT:-}" ]]; then
  [[ -d "$ISAAC_SOURCE_ROOT" ]] || {
    echo "ISAAC_SOURCE_ROOT does not exist: $ISAAC_SOURCE_ROOT" >&2
    exit 2
  }
  cmake_args+=("-DISAAC_SOURCE_ROOT=$ISAAC_SOURCE_ROOT")
fi

if [[ -n "${ISAAC_CARB_LIBRARY:-}" ]]; then
  [[ -f "$ISAAC_CARB_LIBRARY" ]] || {
    echo "ISAAC_CARB_LIBRARY does not exist: $ISAAC_CARB_LIBRARY" >&2
    exit 2
  }
  cmake_args+=("-DISAAC_CARB_LIBRARY=$ISAAC_CARB_LIBRARY")
fi

if [[ -n "${ISAAC_CARB_INCLUDE_OVERRIDE:-}" ]]; then
  [[ -d "$ISAAC_CARB_INCLUDE_OVERRIDE/carb" ]] || {
    echo "ISAAC_CARB_INCLUDE_OVERRIDE must contain carb/: $ISAAC_CARB_INCLUDE_OVERRIDE" >&2
    exit 2
  }
  cmake_args+=("-DISAAC_CARB_INCLUDE_OVERRIDE=$ISAAC_CARB_INCLUDE_OVERRIDE")
fi

if [[ -n "${ISAAC_USD_RUNTIME_DIR:-}" ]]; then
  [[ -f "$ISAAC_USD_RUNTIME_DIR/libusd_tf.so" ]] || {
    echo "ISAAC_USD_RUNTIME_DIR must contain libusd_tf.so: $ISAAC_USD_RUNTIME_DIR" >&2
    exit 2
  }
  cmake_args+=("-DISAAC_USD_RUNTIME_DIR=$ISAAC_USD_RUNTIME_DIR")
fi

rm -rf "$BUILD"
rm -f "$PLUGIN"
cmake "${cmake_args[@]}"
cmake --build "$BUILD" -j

[[ -f "$MATERIALIZED_PLUGIN" ]] || {
  echo "plugin not produced in materialized source tree: $MATERIALIZED_PLUGIN" >&2
  exit 4
}
mkdir -p "$(dirname "$PLUGIN")"
install -m 0755 "$MATERIALIZED_PLUGIN" "$PLUGIN"

echo "CPU_PROVIDER_PLUGIN=$PLUGIN"
if command -v readelf >/dev/null 2>&1; then
  readelf -h "$PLUGIN" >/dev/null || {
    echo "provider output is not a readable ELF shared object: $PLUGIN" >&2
    exit 4
  }
  # Do not use `readelf ... | grep -q` under `set -o pipefail`: grep exits as
  # soon as it finds the symbol, which can SIGPIPE readelf and turn a valid
  # match into rc=141. Persist the small audit outputs and inspect the files.
  PROVIDER_SYMBOLS="$BUILD/provider-readelf-ws.txt"
  PROVIDER_DYNAMIC="$BUILD/provider-readelf-d.txt"
  readelf -Ws "$PLUGIN" > "$PROVIDER_SYMBOLS"
  grep -q 'isaacRadeonAuditJointState' "$PROVIDER_SYMBOLS" || {
    echo "P12 JointState audit symbol missing from provider plugin" >&2
    exit 4
  }
  echo "P12_JOINTSTATE_AUDIT_SYMBOL=PASS"
  echo "=== DT_NEEDED ==="
  readelf -d "$PLUGIN" > "$PROVIDER_DYNAMIC"
  grep 'Shared library:' "$PROVIDER_DYNAMIC" || true
  if grep -qE 'libcuda\.so|libcudart\.so' "$PROVIDER_DYNAMIC"; then
    echo "CPU_PROVIDER_CUDA_HARDLINK=YES" >&2
    exit 5
  fi
fi
echo "CPU_PROVIDER_CUDA_HARDLINK=NO"
