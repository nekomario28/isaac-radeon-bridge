#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Official-parity ROS 2 environment setup for isaac-radeon-bridge.
# Usage: source ./setup_ros_env.sh

if [[ -n "${ZSH_VERSION:-}" ]]; then
  eval '_irb_ros_self="${(%):-%x}"'
else
  _irb_ros_self="${BASH_SOURCE[0]}"
fi
_irb_ros_root="$(cd "$(dirname "$(readlink -f "$_irb_ros_self" 2>/dev/null || printf '%s' "$_irb_ros_self")")" && pwd)"
# shellcheck source=scripts/radeon-compat-env.sh
source "$_irb_ros_root/scripts/radeon-compat-env.sh"

_irb_isaac="${ISAAC_ROOT:-$(isaac_radeon_detect_isaac_root 2>/dev/null || true)}"
if [[ -n "$_irb_isaac" ]]; then
  _irb_default_distro="humble"
  if [[ -f /etc/os-release ]]; then
    _irb_ver="$(awk -F= '/^VERSION_ID=/{gsub(/"/,"",$2); print $2}' /etc/os-release 2>/dev/null || true)"
    if [[ "$_irb_ver" == "24.04" ]]; then
      _irb_default_distro="jazzy"
    elif [[ "$_irb_ver" == "22.04" ]]; then
      _irb_default_distro="humble"
    fi
  fi

  if [[ -z "${ROS_DISTRO:-}" ]]; then
    export ROS_DISTRO="$_irb_default_distro"
    _irb_ros_core="$_irb_isaac/exts/isaacsim.ros2.core"
    if [[ -d "$_irb_ros_core/$ROS_DISTRO/lib" ]]; then
      case ":${LD_LIBRARY_PATH:-}:" in
        *":$_irb_ros_core/$ROS_DISTRO/lib:"*) ;;
        *) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$_irb_ros_core/$ROS_DISTRO/lib" ;;
      esac
    fi
    if [[ -d "$_irb_ros_core/$ROS_DISTRO/rclpy" ]]; then
      export ISAAC_RADEON_ROS2_BUNDLE="${ISAAC_RADEON_ROS2_BUNDLE:-$_irb_ros_core/$ROS_DISTRO}"
    fi
  fi
fi

if [[ -z "${RMW_IMPLEMENTATION:-}" ]]; then
  export RMW_IMPLEMENTATION="rmw_fastrtps_cpp"
fi

unset _irb_ros_self _irb_ros_root _irb_isaac _irb_default_distro _irb_ver _irb_ros_core
