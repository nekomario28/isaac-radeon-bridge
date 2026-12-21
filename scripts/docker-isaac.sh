#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Concise Docker launcher for NVIDIA Isaac Sim on AMD Radeon Linux.
#
# Passes /dev/dri, /dev/kfd, persistent Kit/ZLUDA caches, current directory as
# /workspace, and X11 display (when DISPLAY is set) automatically.
#
# Usage:
#   ./scripts/docker-isaac.sh                                   # Interactive shell
#   ./scripts/docker-isaac.sh isaac-sim.sh                      # Full GUI Editor
#   ./scripts/docker-isaac.sh python.sh my_script.py            # Run script from $PWD
#   ./scripts/docker-isaac.sh isaac-sim.compatibility_check.sh  # Environment check
#
# Options:
#   --image TAG         Docker image (default: local isaac-radeon-overlay:latest if
#                       present, else ghcr.io/nekomario28/isaac-radeon-bridge:latest)
#   --isaac-root DIR    Host Isaac Sim directory mounted read-only at /isaac-sim
#   --dry-run           Print the docker run command without executing
#   -h, --help          Show this help

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"

IMAGE="${ISAAC_RADEON_DOCKER_IMAGE:-}"
ISAAC_OVERRIDE="${ISAAC_ROOT:-}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image)
      [[ $# -ge 2 ]] || { echo "--image requires a tag" >&2; exit 2; }
      IMAGE="$2"
      shift 2
      ;;
    --isaac-root)
      [[ $# -ge 2 ]] || { echo "--isaac-root requires a directory" >&2; exit 2; }
      ISAAC_OVERRIDE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      sed -n '4,21p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [[ -z "$IMAGE" ]]; then
  if command -v docker >/dev/null 2>&1 && docker image inspect isaac-radeon-overlay:latest >/dev/null 2>&1; then
    IMAGE="isaac-radeon-overlay:latest"
  else
    IMAGE="ghcr.io/nekomario28/isaac-radeon-bridge:latest"
  fi
fi

if [[ -n "$ISAAC_OVERRIDE" ]]; then
  HOST_ISAAC="$ISAAC_OVERRIDE"
else
  HOST_ISAAC="$(isaac_radeon_detect_isaac_root 2>/dev/null || printf '%s' "$HOME/isaacsim")"
fi

if [[ -d "$HOST_ISAAC" ]]; then
  HOST_ISAAC="$(cd "$HOST_ISAAC" && pwd)"
elif (( DRY_RUN == 0 )); then
  echo "docker-isaac.sh: Isaac Sim directory not found: $HOST_ISAAC" >&2
  echo "Set ISAAC_ROOT or pass --isaac-root /path/to/isaacsim" >&2
  exit 2
fi

docker_args=(
  docker run --rm --network host --ipc host
  --device=/dev/dri
)
if [[ -e /dev/kfd ]]; then
  docker_args+=(--device=/dev/kfd)
fi
docker_args+=(
  --group-add=video
  --group-add=render
  -e ISAAC_ROOT=/isaac-sim
  -e "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}"
  -v "$HOST_ISAAC:/isaac-sim:ro"
  -v "$PWD:/workspace"
  -w /workspace
  -v isaac-radeon-kit-data:/isaac-sim/kit/data
  -v isaac-radeon-kit-cache:/isaac-sim/kit/cache
  -v isaac-radeon-zluda-cache:/root/.cache
)

if [[ -n "${ISAAC_RADEON_VK_DEVICE:-}" ]]; then
  docker_args+=(-e "ISAAC_RADEON_VK_DEVICE=$ISAAC_RADEON_VK_DEVICE")
fi
if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
  docker_args+=(-e "HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION")
fi

# Forward X11 display automatically when running GUI sessions
if [[ -n "${DISPLAY:-}" ]]; then
  docker_args+=(-e "DISPLAY=$DISPLAY" -e QT_X11_NO_MITSHM=1)
  [[ -d /tmp/.X11-unix ]] && docker_args+=(-v /tmp/.X11-unix:/tmp/.X11-unix:rw)
  [[ -n "${XAUTHORITY:-}" && -f "$XAUTHORITY" ]] && docker_args+=(-e "XAUTHORITY=$XAUTHORITY" -v "$XAUTHORITY:$XAUTHORITY:ro")
fi

if [[ -t 0 && -t 1 ]]; then
  docker_args+=(-it)
fi

if [[ $# -eq 0 ]]; then
  cmd=(bash)
else
  cmd=("$@")
fi

if (( DRY_RUN == 1 )); then
  printf '%q ' "${docker_args[@]}" "$IMAGE" "${cmd[@]}"
  echo ""
  exit 0
fi

exec "${docker_args[@]}" "$IMAGE" "${cmd[@]}"
