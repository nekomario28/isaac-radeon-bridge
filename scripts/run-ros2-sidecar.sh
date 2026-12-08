#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# One-command ROS 2 sidecar container (Humble / Jazzy / Kilted / Rolling) paired
# with host-native AMD Radeon Isaac Sim (`./isaac-sim.sh`) over host-network DDS.
#
# Ideal for Arch / CachyOS / Fedora hosts running external Ubuntu/ROS 2 projects
# such as TurtleBot3 Lime (Nav2 + MoveIt 2 + RViz2) without NVIDIA Container Toolkit.

set -euo pipefail

DISTRO="humble"
IMAGE=""
WS_DIR=""
DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
RMW="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
ENABLE_GUI=1
RUN_BUILD=0
DRY_RUN=0
CONTAINER_NAME=""
CMD_ARGS=()

usage() {
  cat <<'EOF'
Usage: run-ros2-sidecar.sh [options] [-- command...]

Options:
  --distro NAME     ROS 2 distro: humble | jazzy | kilted | rolling (default: humble)
  --image IMG       Override Docker image (default: osrf/ros:<distro>-desktop)
  --ws DIR          Host ROS 2 workspace directory to mount at /ros_ws
  --domain ID       ROS_DOMAIN_ID (default: 0 or $ROS_DOMAIN_ID)
  --rmw IMPL        RMW_IMPLEMENTATION (default: rmw_fastrtps_cpp)
  --build           Run `colcon build --symlink-install` in /ros_ws before command
  --no-gui          Disable X11 / /dev/dri forwarding (headless CLI/nodes only)
  --name NAME       Container name
  --dry-run         Print the docker command without executing it
  -h, --help        Show this help

Examples:
  # Interactive ROS 2 Humble shell with RViz2 & host DDS (e.g. TurtleBot3 Lime, domain 31)
  ./scripts/run-ros2-sidecar.sh --distro humble --domain 31 --ws ~/tb3_ws

  # Build workspace and launch Nav2 + MoveIt 2 directly against host ./isaac-sim.sh
  ./scripts/run-ros2-sidecar.sh --distro humble --domain 31 --ws ~/tb3_ws --build -- \
    ros2 launch turtlebot3_lime_bringup moveit_navigation_use_sim_time.launch.py
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --distro)
      shift
      DISTRO="${1:?--distro requires a value}"
      ;;
    --image)
      shift
      IMAGE="${1:?--image requires a value}"
      ;;
    --ws)
      shift
      WS_DIR="${1:?--ws requires a directory}"
      ;;
    --domain)
      shift
      DOMAIN_ID="${1:?--domain requires an integer}"
      ;;
    --rmw)
      shift
      RMW="${1:?--rmw requires a value}"
      ;;
    --build)
      RUN_BUILD=1
      ;;
    --no-gui)
      ENABLE_GUI=0
      ;;
    --name)
      shift
      CONTAINER_NAME="${1:?--name requires a value}"
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
    --)
      shift
      CMD_ARGS=("$@")
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ -z "$IMAGE" ]]; then
  case "$DISTRO" in
    humble|jazzy|kilted)
      IMAGE="osrf/ros:${DISTRO}-desktop"
      ;;
    rolling)
      IMAGE="ros:rolling-ros-base"
      ;;
    *)
      IMAGE="osrf/ros:${DISTRO}-desktop"
      ;;
  esac
fi

FASTDDS_PROFILE="$(mktemp "${TMPDIR:-/tmp}/isaac-radeon-fastdds.XXXXXX.xml")"
trap 'rm -f "$FASTDDS_PROFILE"' EXIT
cat > "$FASTDDS_PROFILE" <<'XML'
<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>udp_transport</transport_id>
      <type>UDPv4</type>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="isaac_radeon_udp_participant" is_default_profile="true">
    <rtps>
      <userTransports>
        <transport_id>udp_transport</transport_id>
      </userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps>
  </participant>
</profiles>
XML

docker_args=(
  docker run --rm
  --network host
  --ipc host
  -e "ROS_DISTRO=${DISTRO}"
  -e "ROS_DOMAIN_ID=${DOMAIN_ID}"
  -e "RMW_IMPLEMENTATION=${RMW}"
  -e "FASTRTPS_DEFAULT_PROFILES_FILE=/tmp/fastdds-radeon.xml"
  -e "FASTDDS_DEFAULT_PROFILES_FILE=/tmp/fastdds-radeon.xml"
  -v "${FASTDDS_PROFILE}:/tmp/fastdds-radeon.xml:ro"
)

if [[ -t 0 && -t 1 && "${#CMD_ARGS[@]}" -eq 0 ]]; then
  docker_args+=(-it)
fi

if [[ -n "$CONTAINER_NAME" ]]; then
  docker_args+=(--name "$CONTAINER_NAME")
fi

if [[ "$ENABLE_GUI" -eq 1 ]]; then
  if [[ -n "${DISPLAY:-}" ]]; then
    docker_args+=(-e "DISPLAY=${DISPLAY}")
  fi
  if [[ -d /tmp/.X11-unix ]]; then
    docker_args+=(-v /tmp/.X11-unix:/tmp/.X11-unix:rw)
  fi
  if [[ -n "${XAUTHORITY:-}" && -f "${XAUTHORITY}" ]]; then
    docker_args+=(-e "XAUTHORITY=/tmp/.Xauthority" -v "${XAUTHORITY}:/tmp/.Xauthority:ro")
  elif [[ -f "${HOME}/.Xauthority" ]]; then
    docker_args+=(-e "XAUTHORITY=/tmp/.Xauthority" -v "${HOME}/.Xauthority:/tmp/.Xauthority:ro")
  fi
  if [[ -d /dev/dri ]]; then
    docker_args+=(--device /dev/dri:/dev/dri)
  fi
fi

if [[ -n "$WS_DIR" ]]; then
  WS_ABS="$(cd "$WS_DIR" && pwd)"
  docker_args+=(-v "${WS_ABS}:/ros_ws:rw" -w /ros_ws)
fi

inner_cmd="source /opt/ros/${DISTRO}/setup.bash"
if [[ -n "$WS_DIR" && "$RUN_BUILD" -eq 1 ]]; then
  inner_cmd+=" && cd /ros_ws && colcon build --symlink-install"
fi
if [[ -n "$WS_DIR" ]]; then
  inner_cmd+=" && if [ -f /ros_ws/install/setup.bash ]; then source /ros_ws/install/setup.bash; fi"
fi

if [[ "${#CMD_ARGS[@]}" -gt 0 ]]; then
  quoted_cmd=""
  for a in "${CMD_ARGS[@]}"; do
    quoted_cmd+=" $(printf '%q' "$a")"
  done
  inner_cmd+=" && exec${quoted_cmd}"
else
  inner_cmd+=" && exec bash -i"
fi

docker_args+=("$IMAGE" bash -lc "$inner_cmd")

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf 'ROS2_SIDECAR_DRY_RUN='
  printf '%q ' "${docker_args[@]}"
  printf '\n'
  exit 0
fi

command -v docker >/dev/null 2>&1 || {
  echo "docker not found on host" >&2
  exit 2
}

"${docker_args[@]}"
