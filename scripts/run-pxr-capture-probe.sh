#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/scripts/run-storm-window.sh" "${1:-}" "${2:-results/pxr-capture-probe.log}"
