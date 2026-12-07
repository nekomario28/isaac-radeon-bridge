#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-}"
LOG="${2:-results/p11/storm-dome-separation.log}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [log]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ISAAC_RADEON_P11_DOME_OUT_DIR:-${LOG%.log}-captures}"
CLASSIFICATION="${LOG%.log}.classification.json"
mkdir -p "$OUT_DIR" "$(dirname "$LOG")"

export ISAAC_RADEON_P11_VISUAL_PROFILE="p11-storm-dome-separation"
export ISAAC_RADEON_P11_VISUAL_PROBE="$ROOT/scripts/p11-probe-storm-dome-separation.py"
export ISAAC_RADEON_P11_DOME_OUT_DIR="$OUT_DIR"

"$ROOT/scripts/run-p11-storm-visual-fidelity.sh" "$ISAAC" "$LOG"
python3 "$ROOT/scripts/classify-p11-dome-separation.py" "$LOG" | tee "$CLASSIFICATION"
grep -Fq '"classification": "PASS_P11_DOME_SEPARATION_EVIDENCE"' "$CLASSIFICATION"
echo "PASS_P11_DOME_SEPARATION_EVIDENCE"
