#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Official-parity ./warmup.sh cache pre-warmer for AMD Radeon Linux (Hydra Storm + ZLUDA).

set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "$SELF")" && pwd)"

# shellcheck source=scripts/radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"
isaac_radeon_configure_runtime_env "$ROOT"

TASKING_THREAD_CNT="$(nproc --all 2>/dev/null || echo 4)"
TASKING_THREAD_CNT=$(( TASKING_THREAD_CNT > 1 ? TASKING_THREAD_CNT / 2 : 1 ))

if [[ ! -x "$ISAAC_ROOT/kit/kit" ]]; then
  echo "isaac-radeon-bridge: Kit executable not found: $ISAAC_ROOT/kit/kit" >&2
  exit 2
fi

exec "$ISAAC_ROOT/kit/kit" "$ROOT/compat/apps/isaacsim.exp.base.kit" \
  --no-window \
  --ext-folder "$ROOT/extensions" \
  --/plugins/carb.tasking.plugin/threadCount="$TASKING_THREAD_CNT" \
  --/app/quitAfter=5 \
  "$@"
