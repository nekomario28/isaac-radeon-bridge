#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-}"
USD_DEV="${2:-}"
OUT="${3:-results/provider-pipeline-v18}"

[[ -d "$ISAAC" ]] || {
  echo "usage: $0 /path/to/isaac-sim [usd-dev-root] [out-dir]" >&2
  exit 2
}
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "$USD_DEV" ]]; then
  USD_DEV="$ROOT/_deps/usd-release"
fi
if [[ ! -d "$USD_DEV/include/pxr" ]]; then
  echo "USD dev package missing; bootstrapping exact package from Isaac manifest..."
  "$ROOT/scripts/bootstrap-usd-dev.sh" "$ISAAC" "$ROOT" "$USD_DEV"
fi
[[ -d "$USD_DEV/include/pxr" ]] || {
  echo "USD dev root must contain include/pxr after bootstrap: $USD_DEV" >&2
  exit 2
}

mkdir -p "$OUT"
SUMMARY="$OUT/pipeline-summary.json"
SOURCE_ROOT="$ROOT/_deps/isaacsim-source-6.0.1"

say() { printf '\n==== %s ====\n' "$*"; }

summarize() {
  python3 "$ROOT/scripts/summarize-provider-pipeline.py" "$OUT" > "$SUMMARY" || true
  cat "$SUMMARY" 2>/dev/null || true
}

block() {
  local name="$1"
  local code="$2"
  echo "PIPELINE_BLOCK=$name" | tee "$OUT/block.txt"
  summarize
  exit "$code"
}

say 'Gate P0: repo/provider quick audit'
"$ROOT/scripts/provider-quick-audit.sh" | tee "$OUT/quick-audit.txt"

say 'Gate P0.5: exact USD dev/runtime ABI namespace match'
if ! python3 "$ROOT/scripts/probe-usd-dev-match.py" "$ISAAC" "$USD_DEV" \
    | tee "$OUT/usd-dev-match.txt"; then
  block USD_DEV_MISMATCH 9
fi

say 'Gate P1: provider SDK probe'
set +e
"$ROOT/scripts/probe-provider-sdk.sh" "$ISAAC" > "$OUT/provider-sdk.txt" 2>&1
sdk_rc=$?
set -e
cat "$OUT/provider-sdk.txt"

if [[ $sdk_rc -ne 0 ]]; then
  say 'P1 fallback: fetch exact pinned Isaac 6.0.1 headers/source'
  "$ROOT/scripts/prepare-provider-source.sh" "$SOURCE_ROOT" \
    | tee "$OUT/provider-source.txt"
  export ISAAC_SOURCE_ROOT="$SOURCE_ROOT"

  set +e
  "$ROOT/scripts/probe-provider-sdk.sh" "$ISAAC" "$ISAAC_SOURCE_ROOT" \
    > "$OUT/provider-sdk.txt" 2>&1
  sdk_rc=$?
  set -e
  cat "$OUT/provider-sdk.txt"
fi

[[ $sdk_rc -eq 0 ]] || block PROVIDER_SDK 10

if [[ ! -d "$SOURCE_ROOT/.git" ]]; then
  say 'Gate P1.25: prepare pinned source for contract/fallback work'
  "$ROOT/scripts/prepare-provider-source.sh" "$SOURCE_ROOT" \
    | tee "$OUT/provider-source-contract-prep.txt"
fi
export ISAAC_SOURCE_ROOT="$SOURCE_ROOT"

say 'Gate P1.5: pinned Isaac 6.0.1 provider/Raycast contract'
if ! python3 "$ROOT/scripts/audit-raycast-source-contract.py" "$ISAAC_SOURCE_ROOT" \
    | tee "$OUT/raycast-source-contract.txt"; then
  block PINNED_SOURCE_CONTRACT 10
fi

say 'Gate P2: real CPU provider build/link'
set +e
"$ROOT/scripts/build-cpu-provider.sh" "$ISAAC" "$USD_DEV" \
  > "$OUT/provider-build.log" 2>&1
build_rc=$?
set -e
cat "$OUT/provider-build.log"
[[ $build_rc -eq 0 ]] || block PROVIDER_BUILD 11

say 'Gate P3: provider import before experimental.prims'
set +e
"$ROOT/scripts/run-cpu-provider-import.sh" "$ISAAC" "$OUT/provider-import.log"
import_rc=$?
set -e
python3 "$ROOT/scripts/classify-first-failure.py" "$OUT/provider-import.log" \
  | tee "$OUT/provider-import-classification.json"
import_class="$(python3 "$ROOT/scripts/classification-field.py" "$OUT/provider-import-classification.json" classification)"
if [[ $import_rc -ne 0 || "$import_class" != "PASS_CPU_PRIMDATA_PROVIDER_IMPORT" ]]; then
  block PROVIDER_IMPORT 12
fi

say 'Gate P3.5: stock experimental sensor native backend ELF audit'
python3 "$ROOT/scripts/audit-native-sensor-backend.py" "$ISAAC" \
  | tee "$OUT/native-sensor-backend.json"

say 'Gate P3.6: stock sensor loader resolution'
python3 "$ROOT/scripts/audit-stock-sensor-resolution.py" "$ISAAC" \
  | tee "$OUT/stock-sensor-resolution.json"

say 'Gate P4: official one-ray Raycast, expected depth ~= 4m'
set +e
"$ROOT/scripts/run-cpu-provider-raycast.sh" "$ISAAC" "$OUT/official-raycast.log"
ray_rc=$?
set -e
python3 "$ROOT/scripts/classify-first-failure.py" "$OUT/official-raycast.log" \
  | tee "$OUT/official-raycast-classification.json"
ray_class="$(python3 "$ROOT/scripts/classification-field.py" "$OUT/official-raycast-classification.json" classification)"

fallback_rc=0
fallback_class=""
if [[ $ray_rc -ne 0 || "$ray_class" != "PASS_CPU_PROVIDER_OFFICIAL_RAYCAST" ]]; then
  say 'Gate P4F: direct CPU provider + PhysX one-ray fallback'
  set +e
  "$ROOT/scripts/run-cpu-provider-physx-coexist.sh" \
    "$ISAAC" "$OUT/provider-physx-coexist.log"
  fallback_rc=$?
  set -e
  python3 "$ROOT/scripts/classify-first-failure.py" \
    "$OUT/provider-physx-coexist.log" \
    | tee "$OUT/provider-physx-coexist-classification.json"
  fallback_class="$(python3 "$ROOT/scripts/classification-field.py" "$OUT/provider-physx-coexist-classification.json" classification)"
fi

say 'Pipeline summary'
summarize

if [[ $ray_rc -eq 0 && "$ray_class" == "PASS_CPU_PROVIDER_OFFICIAL_RAYCAST" ]]; then
  echo 'PROVIDER_PIPELINE=PASS_OFFICIAL_ONE_RAY'
  exit 0
fi

if [[ $fallback_rc -eq 0 && "$fallback_class" == "PASS_CPU_PROVIDER_PHYSX_COEXIST" ]]; then
  echo 'PROVIDER_PIPELINE=BLOCK_STOCK_SENSOR_BUT_LOWER_LAYERS_GREEN'
  exit 13
fi

echo 'PROVIDER_PIPELINE=BLOCK_OFFICIAL_RAYCAST_AND_FALLBACK'
exit 14
