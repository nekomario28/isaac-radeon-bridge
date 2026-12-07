#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
OUT_DIR="${2:-results/offline-audit}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [output-dir]" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$OUT_DIR"

"$ROOT/scripts/static-audit.sh" | tee "$OUT_DIR/pre-repo-static.txt"
"$ROOT/scripts/probe-isaac-install.sh" "$ISAAC" "$OUT_DIR/isaac-install.txt"
python3 "$ROOT/scripts/audit-native-deps.py" "$ISAAC" > "$OUT_DIR/native-deps.json"
"$ROOT/scripts/probe-cachyos-compat.sh" "$ISAAC" "$OUT_DIR/native-deps.json" | tee "$OUT_DIR/cachyos-compat.txt"
python3 "$ROOT/scripts/summarize-native-boundary.py" "$OUT_DIR/native-deps.json" > "$OUT_DIR/native-boundary.json"
python3 "$ROOT/scripts/audit-usd-runtime.py" "$ISAAC" > "$OUT_DIR/usd-runtime.json"
python3 "$ROOT/scripts/audit-native-sensor-backend.py" "$ISAAC" > "$OUT_DIR/native-sensor-backend.json"
if [[ -n "${ISAAC_SOURCE_ROOT:-}" && -d "${ISAAC_SOURCE_ROOT}" ]]; then
  python3 "$ROOT/scripts/audit-pinned-sensor-source.py" "$ISAAC_SOURCE_ROOT" > "$OUT_DIR/pinned-sensor-source.json"
fi

("$ROOT/scripts/probe-provider-sdk.sh" "$ISAAC" > "$OUT_DIR/provider-sdk.txt" 2>&1 || true)

BASE_APP="$ISAAC/apps/isaacsim.exp.base.kit"
if [[ -f "$BASE_APP" ]]; then
  python3 "$ROOT/scripts/audit-kit-app.py" "$BASE_APP" > "$OUT_DIR/base-app.json"
  python3 "$ROOT/scripts/compare-kit-profiles.py" \
    "$ROOT/apps/isaac.radeon.storm.core.kit" "$BASE_APP" \
    > "$OUT_DIR/storm-core-vs-base.json"
fi

python3 "$ROOT/scripts/audit-extension-manifests.py" "$ISAAC" \
  omni.hydra.pxr omni.kit.compatibility_mode omni.usd \
  > "$OUT_DIR/extensions-storm-core.json"
python3 "$ROOT/scripts/audit-extension-manifests.py" "$ISAAC" \
  omni.physx omni.usd \
  > "$OUT_DIR/extensions-physx.json"

python3 "$ROOT/scripts/summarize-offline-audit.py" "$OUT_DIR" > "$OUT_DIR/SUMMARY.json"
python3 - "$OUT_DIR/SUMMARY.json" <<'PY_OFFLINE_SUMMARY' | tee "$OUT_DIR/SUMMARY.txt"
import json, sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
print("OFFLINE_AUDIT_COMPLETED=1")
print("OFFLINE_AUDIT_STATUS=" + d["status"])
print("USD_CORE_READY=" + str(d["usd_core_ready"]).lower())
print("STORM_VULKAN_PRESENT=" + str(d["storm_vulkan_present"]).lower())
print("PROVIDER_SDK_READY=" + str(d["provider_sdk_ready"]).lower())
print("HOST_ABI_UNRESOLVED=" + ",".join(d["host_abi_unresolved_sonames"]))
print("EXPECTED_NVIDIA_UNRESOLVED=" + ",".join(d["expected_nvidia_unresolved_sonames"]))
PY_OFFLINE_SUMMARY
