#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Official-parity ./clear_caches.sh for AMD Radeon Linux (OV shaders + Warp + ZLUDA cache).

set -euo pipefail

AUTO_YES=0
for arg in "$@"; do
  case "$arg" in
    -y|--yes) AUTO_YES=1 ;;
    -h|--help)
      echo "Usage: clear_caches.sh [-y|--yes]"
      exit 0
      ;;
  esac
done

TARGETS=(
  "${XDG_CACHE_HOME:-$HOME/.cache}/ov/shaders"
  "${XDG_CACHE_HOME:-$HOME/.cache}/zluda"
)

echo "Clearing Caches Script (isaac-radeon-bridge)"
echo "Note: This script will delete the following cache folders:"
for t in "${TARGETS[@]}"; do
  echo "  - $t"
done

if (( AUTO_YES == 0 )); then
  read -r -p "Are you sure (Y/[N])? " REPLY
  if [[ ! "$REPLY" =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
  fi
fi

for t in "${TARGETS[@]}"; do
  rm -rf "$t"
done
echo "Clearing caches DONE."
