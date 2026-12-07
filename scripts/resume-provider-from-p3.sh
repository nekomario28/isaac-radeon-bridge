#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-}"
OUT="${2:-results/provider-resume-p3-v19}"

[[ -d "$ISAAC" ]] || {
  echo "usage: $0 /path/to/isaac-sim [out-dir]" >&2
  exit 2
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLUGIN="$ROOT/extensions/isaac.radeon.primdata.cpu/bin/libisaac.radeon.primdata.cpu.plugin.so"

[[ -f "$PLUGIN" ]] || {
  echo "CPU provider plugin is not built: $PLUGIN" >&2
  echo "Run run-provider-pipeline.sh first, or build-cpu-provider.sh." >&2
  exit 3
}

mkdir -p "$OUT"

echo "==== P3: provider import ===="
set +e
"$ROOT/scripts/run-cpu-provider-import.sh" "$ISAAC" "$OUT/provider-import.log"
import_rc=$?
set -e
python3 "$ROOT/scripts/classify-first-failure.py" "$OUT/provider-import.log" \
  | tee "$OUT/provider-import-classification.json"
import_class="$(python3 "$ROOT/scripts/classification-field.py" "$OUT/provider-import-classification.json" classification)"
if [[ $import_rc -ne 0 || "$import_class" != "PASS_CPU_PRIMDATA_PROVIDER_IMPORT" ]]; then
  echo "PROVIDER_RESUME_P3=BLOCK_PROVIDER_IMPORT"
  exit 12
fi

echo "==== P3.5: stock sensor native backend ELF audit ===="
python3 "$ROOT/scripts/audit-native-sensor-backend.py" "$ISAAC" \
  | tee "$OUT/native-sensor-backend.json"

echo "==== P3.6: stock sensor loader resolution ===="
python3 "$ROOT/scripts/audit-stock-sensor-resolution.py" "$ISAAC" \
  | tee "$OUT/stock-sensor-resolution.json"

echo "==== P4: official one-ray Raycast ===="
set +e
"$ROOT/scripts/run-cpu-provider-raycast.sh" "$ISAAC" "$OUT/official-raycast.log"
ray_rc=$?
set -e
python3 "$ROOT/scripts/classify-first-failure.py" "$OUT/official-raycast.log" \
  | tee "$OUT/official-raycast-classification.json"
ray_class="$(python3 "$ROOT/scripts/classification-field.py" "$OUT/official-raycast-classification.json" classification)"

if [[ $ray_rc -ne 0 || "$ray_class" != "PASS_CPU_PROVIDER_OFFICIAL_RAYCAST" ]]; then
  echo "==== P4F: provider + direct CPU PhysX raycast fallback ===="
  set +e
  "$ROOT/scripts/run-cpu-provider-physx-coexist.sh" \
    "$ISAAC" "$OUT/provider-physx-coexist.log"
  fallback_rc=$?
  set -e
  python3 "$ROOT/scripts/classify-first-failure.py" \
    "$OUT/provider-physx-coexist.log" \
    | tee "$OUT/provider-physx-coexist-classification.json" || true
  exit "$fallback_rc"
fi

echo "PROVIDER_RESUME_P3=PASS_OFFICIAL_ONE_RAY"
