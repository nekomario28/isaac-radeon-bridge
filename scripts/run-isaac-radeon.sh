#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC="${ISAAC_ROOT:-${ISAAC:-$HOME/isaacsim}}"
KIT="$ISAAC/kit/kit"
APP="$ROOT/apps/isaac.radeon.full.kit"
WITH_CPU_PROVIDER=0
WITH_ROS2=0
USER_ARGS=()

usage() {
  cat <<'EOF'
Usage: run-isaac-radeon.sh [--with-cpu-provider] [--with-ros2] [Isaac Sim arguments...]

Launches the Radeon daily-use Isaac Sim editor with PXR/Storm rendering,
PhysX simulation, Stage/Property/Toolbar UI, and the URDF importer.

Environment:
  ISAAC_ROOT              Isaac Sim installation root (default: ~/isaacsim)
  ISAAC_RADEON_VK_DEVICE  Mesa PCI selector, for example 1002:747e
  MESA_VK_DEVICE_SELECT   Existing Mesa device choice is preserved
  ISAAC_RADEON_ZLUDA_DIR  Existing ZLUDA directory containing libcuda.so.1
  ISAAC_RADEON_DISABLE_ZLUDA=1
                          Disable the default ZLUDA CUDA-compatibility lane
  ISAAC_RADEON_DISABLE_STORM_SHADOWS=1
                          Disable the default native OpenUSD Hydra Storm shadow-map bridge
  ISAAC_RADEON_COMPAT_TRACE
                          Optional path for structured JSONL Real->Served shim trace

Options:
  --with-cpu-provider     Enable the experimental Radeon CPU primdata provider.
                          This is opt-in because it is not a complete replacement
                          for the stock primdata provider.
  --with-ros2             Enable the Radeon CPU ROS 2 bridge. Uses Isaac Sim's
                          bundled Humble rclpy without the CUDA-linked official
                          isaacsim.ros2.bridge native plugin. Publishes /clock
                          plus on-demand /camera/image_raw, /camera/camera_info,
                          /camera/image/compressed, /camera/depth/image_raw, and
                          /camera/depth/camera_info; with the CPU provider it also
                          exposes /joint_states and joint_command.
  -h, --help              Show this help.
EOF
}

for arg in "$@"; do
  case "$arg" in
    --with-cpu-provider)
      WITH_CPU_PROVIDER=1
      ;;
    --with-ros2)
      WITH_ROS2=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      USER_ARGS+=("$arg")
      ;;
  esac
done

[[ -x "$KIT" ]] || {
  echo "Isaac Sim Kit executable not found or not executable: $KIT" >&2
  echo "Set ISAAC_ROOT to the Isaac Sim installation directory." >&2
  exit 2
}
[[ -f "$APP" ]] || {
  echo "Radeon Isaac Sim app not found: $APP" >&2
  exit 2
}

# Reuse the same device-selection authority as the evidence runners without
# carrying their probe-only Python/Warp defaults into the interactive session.
python_no_user_site_was_set=0
warp_version_was_set=0
if [[ -v PYTHONNOUSERSITE ]]; then
  python_no_user_site_was_set=1
  saved_python_no_user_site="$PYTHONNOUSERSITE"
fi
if [[ -v ISAAC_RADEON_WARP_VERSION ]]; then
  warp_version_was_set=1
  saved_warp_version="$ISAAC_RADEON_WARP_VERSION"
fi
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device
if (( python_no_user_site_was_set == 1 )); then
  export PYTHONNOUSERSITE="$saved_python_no_user_site"
else
  unset PYTHONNOUSERSITE
fi
if (( warp_version_was_set == 1 )); then
  export ISAAC_RADEON_WARP_VERSION="$saved_warp_version"
else
  unset ISAAC_RADEON_WARP_VERSION
fi

configure_zluda_cuda_compat() {
  [[ "${ISAAC_RADEON_DISABLE_ZLUDA:-0}" != "1" ]] || return 0

  local zluda_dir="${ISAAC_RADEON_ZLUDA_DIR:-}"
  if [[ -z "$zluda_dir" ]]; then
    zluda_dir="$($ROOT/scripts/bootstrap-zluda.sh)"
  fi
  [[ -f "$zluda_dir/libcuda.so.1" ]] || {
    echo "ZLUDA libcuda.so.1 not found: $zluda_dir" >&2
    return 5
  }

  local pci_id="${ISAAC_RADEON_VK_DEVICE:-1002:747e}"
  pci_id="${pci_id%!}"
  local pci_snapshot pci_bus
  pci_snapshot="$(lspci -Dnn 2>/dev/null)" || {
    echo "Could not enumerate PCI devices" >&2
    return 5
  }
  pci_bus="$(awk -v id="[$pci_id]" '
    !found && index(tolower($0), tolower(id)) { print $1; found=1 }
  ' <<< "$pci_snapshot")"
  [[ -n "$pci_bus" ]] || {
    echo "Could not resolve PCI bus for Radeon device $pci_id" >&2
    return 5
  }

  local vulkan_snapshot vulkan_uuid
  vulkan_snapshot="$(vulkaninfo --summary 2>/dev/null)" || {
    echo "Could not enumerate Vulkan devices" >&2
    return 5
  }
  vulkan_uuid="$(awk '
    !found && /^[[:space:]]*deviceUUID[[:space:]]*=/ {
      sub(/^[^=]*=[[:space:]]*/, "", $0); print $0; found=1
    }
  ' <<< "$vulkan_snapshot")"
  [[ "$vulkan_uuid" =~ ^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$ ]] || {
    echo "Could not resolve selected RADV Vulkan device UUID" >&2
    return 5
  }

  local shim
  shim="$($ROOT/scripts/ensure-zluda-radv-uuid-shim.sh)"

  export ISAAC_RADEON_ZLUDA_DIR="$zluda_dir"
  export ISAAC_RADEON_ZLUDA_PCI_BUS_ID="$pci_bus"
  export ISAAC_RADEON_VULKAN_DEVICE_UUID="$vulkan_uuid"
  export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-${ISAAC_RADEON_HIP_DEVICE_INDEX:-0}}"
  export LD_PRELOAD="$shim${LD_PRELOAD:+:$LD_PRELOAD}"
  export LD_LIBRARY_PATH="$zluda_dir:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

configure_storm_shadow_bridge() {
  [[ "${ISAAC_RADEON_DISABLE_STORM_SHADOWS:-0}" != "1" ]] || return 0
  local shadow_shim
  shadow_shim="$($ROOT/scripts/ensure-pxr-storm-shadow-shim.sh)"
  export ISAAC_RADEON_STORM_SHADOWS="${ISAAC_RADEON_STORM_SHADOWS:-1}"
  export ISAAC_RADEON_STORM_STAGE_LIGHTING="${ISAAC_RADEON_STORM_STAGE_LIGHTING:-1}"
  export LD_PRELOAD="$shadow_shim${LD_PRELOAD:+:$LD_PRELOAD}"
}

configure_zluda_cuda_compat
configure_storm_shadow_bridge

KIT_ARGS=(
  --vulkan
  --ext-folder "$ROOT/extensions"
  --ext-folder "$ISAAC/exts"
  --ext-folder "$ISAAC/extscache"
  --ext-folder "$ISAAC/extsDeprecated"
  --enable omni.kit.compatibility_mode
  --enable omni.hydra.pxr
  --enable omni.kit.viewport.pxr
  --/persistent/exts/omni.kit.compatibility_mode/forceCompatibilityMode=true
  --/exts/omni.kit.compatibility_mode/stormOnly=true
  --/exts/omni.kit.compatibility_mode/enableRendererCompatibilityMode=true
  --/exts/omni.kit.compatibility_mode/disableRaytracing=true
  --/renderer/enabled=pxr
  --/renderer/multiGpu/enabled=false
  --/rtx/hydra/supportMultiTickRate=false
  --/pxr/rendermode=HdStormRendererPlugin
)

if [[ "${ISAAC_RADEON_DISABLE_STORM_SHADOWS:-0}" != "1" ]]; then
  KIT_ARGS+=(--/app/useFabricSceneDelegate=false)
fi

if (( WITH_CPU_PROVIDER == 1 )); then
  PLUGIN="$ROOT/extensions/isaac.radeon.primdata.cpu/bin/libisaac.radeon.primdata.cpu.plugin.so"
  [[ -f "$PLUGIN" ]] || {
    echo "CPU provider plugin is not built: $PLUGIN" >&2
    echo "Build it first with scripts/build-cpu-provider.sh." >&2
    exit 3
  }
  KIT_ARGS+=(
    --enable isaac.radeon.primdata.cpu
    --enable isaacsim.core.experimental.prims
    --/exts/isaacsim.core.experimental.prims/prim_data_reader_provider_extension=isaac.radeon.primdata.cpu
  )
  export ISAAC_RADEON_CPU_PROVIDER=1
else
  export ISAAC_RADEON_CPU_PROVIDER=0
fi

if (( WITH_ROS2 == 1 )); then
  ROS2_BUNDLE="$ISAAC/exts/isaacsim.ros2.core/humble"
  [[ -d "$ROS2_BUNDLE/rclpy" && -d "$ROS2_BUNDLE/lib" ]] || {
    echo "Isaac Sim bundled Humble ROS 2 runtime not found: $ROS2_BUNDLE" >&2
    exit 4
  }
  export ISAAC_RADEON_ROS2_BUNDLE="$ROS2_BUNDLE"
  export ROS_DISTRO="${ROS_DISTRO:-humble}"
  export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
  # Build/refresh the Vulkan depth backend while host tools still resolve
  # against host libraries. Isaac's bundled Humble libssl is intentionally
  # added only afterwards; otherwise system git/curl can fail during bootstrap.
  "$ROOT/scripts/ensure-p17-ray-backend.sh" >/dev/null
  export ISAAC_RADEON_VULKAN_RAY_LIB="$ROOT/build/p17/libisaac_radeon_vulkan_ray.so"
  export ISAAC_RADEON_VULKAN_RAY_SPV="$ROOT/build/p17/shaders/ray-query.comp.spv"
  export LD_LIBRARY_PATH="$ROS2_BUNDLE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  if (( WITH_CPU_PROVIDER == 1 )); then
    KIT_ARGS+=(--enable isaacsim.sensors.experimental.physics)
  fi
  KIT_ARGS+=(--enable isaac.radeon.ros2.cpu)
fi

echo "ISAAC_RADEON_INTERACTIVE=1"
echo "ISAAC_ROOT=$ISAAC"
echo "ISAAC_RADEON_APP=$APP"
echo "MESA_VK_DEVICE_SELECT=${MESA_VK_DEVICE_SELECT:-<unset>}"
echo "ZLUDA_CUDA_COMPAT=$([[ "${ISAAC_RADEON_DISABLE_ZLUDA:-0}" == "1" ]] && echo disabled || echo enabled)"
if [[ "${ISAAC_RADEON_DISABLE_ZLUDA:-0}" != "1" ]]; then
  echo "ZLUDA_DIR=${ISAAC_RADEON_ZLUDA_DIR}"
  echo "ZLUDA_PCI_BUS_ID=${ISAAC_RADEON_ZLUDA_PCI_BUS_ID}"
  echo "VULKAN_DEVICE_UUID=${ISAAC_RADEON_VULKAN_DEVICE_UUID}"
  echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES}"
fi
echo "STORM_SHADOW_BRIDGE=$([[ "${ISAAC_RADEON_DISABLE_STORM_SHADOWS:-0}" == "1" ]] && echo disabled || echo enabled)"
echo "CPU_PRIMDATA_PROVIDER=$WITH_CPU_PROVIDER"
echo "CPU_ROS2_BRIDGE=$WITH_ROS2"

exec "$KIT" "$APP" "${KIT_ARGS[@]}" "${USER_ARGS[@]}"
