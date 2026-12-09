#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Official-parity compatibility check script for AMD Radeon Linux.

set -euo pipefail

CALLER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "$SELF")" && pwd)"

if [[ -z "${ISAAC_ROOT:-}" && ( -x "$CALLER_DIR/kit/kit" || ( -d "$CALLER_DIR/exts" && -d "$CALLER_DIR/extscache" ) ) ]]; then
  export ISAAC_ROOT="$CALLER_DIR"
fi

exec "$ROOT/scripts/setup-radeon-env.sh" --doctor "$@"
