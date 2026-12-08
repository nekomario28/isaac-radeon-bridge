#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Unified user-friendly CLI (`isaac-radeon`) for AMD Radeon Isaac Sim, ROS 2,
# external USD auto-routing, URDF preview, and NVIDIA Isaac Lab.

set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "$SELF")/.." && pwd)"

usage() {
  cat <<'EOF'
isaac-radeon — Seamless AMD Radeon toolkit for NVIDIA Isaac Sim, ROS 2 & Isaac Lab

Usage:
  isaac-radeon sim [isaac-sim.sh args...]           Launch Isaac Sim editor (Hydra Storm + ZLUDA)
  isaac-radeon newton [args...]                     Launch Isaac Sim with Newton GPU physics
  isaac-radeon open <scene.usd> [extra args...]     Open any USD & auto-route RTX sensor nodes
  isaac-radeon urdf <robot.urdf> [extra args...]    Import URDF onto a shadowed studio stage
  isaac-radeon python [python.sh args...]           Run unmodified Isaac Sim Python scripts
  isaac-radeon inspect-usd <scene.usd> [--json]     Inspect USD for RTX nodes & ROS 2 topics
  isaac-radeon route-usd <in.usd> -o <out.usda>     Generate non-destructive Radeon overlay USD
  isaac-radeon ros2-sidecar [options...] [-- cmd]   Launch ROS 2 Humble/Jazzy/Rolling sidecar
  isaac-radeon lab [bootstrap|verify|train|...]     Run official NVIDIA Isaac Lab v3.0.0
  isaac-radeon doctor [--json]                      Inspect AMD GPU, RADV, ROCm & shims
  isaac-radeon version                              Show isaac-radeon-bridge version
EOF
}

cmd="${1:-}"
if [[ -z "$cmd" || "$cmd" == "-h" || "$cmd" == "--help" ]]; then
  usage
  exit 0
fi
shift

case "$cmd" in
  sim)
    exec "$ROOT/isaac-sim.sh" "$@"
    ;;
  newton)
    exec "$ROOT/isaac-sim.newton.sh" "$@"
    ;;
  open)
    [[ $# -ge 1 ]] || { echo "isaac-radeon open requires <scene.usd>" >&2; exit 2; }
    usd="$1"
    shift
    exec "$ROOT/isaac-sim.sh" --open "$usd" "$@"
    ;;
  urdf)
    [[ $# -ge 1 ]] || { echo "isaac-radeon urdf requires <robot.urdf>" >&2; exit 2; }
    urdf="$1"
    shift
    exec "$ROOT/isaac-sim.sh" --urdf "$urdf" "$@"
    ;;
  python)
    exec "$ROOT/python.sh" "$@"
    ;;
  inspect-usd)
    exec "$ROOT/scripts/radeon-usd-compat.py" inspect "$@"
    ;;
  route-usd)
    exec "$ROOT/scripts/radeon-usd-compat.py" route "$@"
    ;;
  ros2-sidecar)
    exec "$ROOT/scripts/run-ros2-sidecar.sh" "$@"
    ;;
  lab)
    exec "$ROOT/scripts/run-isaaclab-radeon.sh" "$@"
    ;;
  doctor)
    exec "$ROOT/scripts/setup-radeon-env.sh" --doctor "$@"
    ;;
  version|--version|-v)
    cat "$ROOT/VERSION"
    ;;
  *)
    echo "Unknown subcommand: $cmd" >&2
    usage >&2
    exit 2
    ;;
esac
