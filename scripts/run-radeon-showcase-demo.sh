#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export ISAAC_RADEON_STORM_SHADOWS="${ISAAC_RADEON_STORM_SHADOWS:-1}"
export ISAAC_RADEON_STORM_STAGE_LIGHTING="${ISAAC_RADEON_STORM_STAGE_LIGHTING:-1}"

exec "$ROOT/scripts/run-isaac-radeon.sh" \
  --/app/useFabricSceneDelegate=false \
  --/rtx/useViewLightingMode=false \
  --/persistent/app/hydra/delegates/common/omniGlobalLightAdjustment=1.0 \
  --/app/renderer/resolution/width=1280 \
  --/app/renderer/resolution/height=720 \
  --exec "$ROOT/scripts/demo-radeon-full-showcase.py" \
  "$@"
