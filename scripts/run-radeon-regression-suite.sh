#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# One-command integrated offline & live AMD Radeon hardware regression runner.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1

PROFILE="quick"
ONLY_GATES=""
DRY_RUN=0
CONTINUE_ON_ERROR=0
JSON_SUMMARY=""
LOG_DIR=""
LIST_ONLY=0
CHECK_BASELINE=0
BASELINE_PATH=""

usage() {
  cat <<'EOF'
Usage: scripts/run-radeon-regression-suite.sh [OPTIONS]

One-command integrated regression runner for isaac-radeon-bridge on AMD Radeon Linux.
Enforces BOTH exit code == 0 and structured PASS markers for every gate (fail-fast by default).

Profiles:
  --offline             Run zero-GPU offline/static/unit/patch/doctor gates (~8s).
  --quick               Run --offline + core real-Radeon hardware gates (default):
                        kitless-pathtracer, pathtracer-v73-kitless-v2, pathtracer-v73-adversarial,
                        isaaclab-cuda-graph, physx-mesh-collisions, physx-gpu-cpu-parity, pathtracer-v72.
  --full                Run --quick + extended hardware gates:
                        official-compat, storm-visual-fidelity, pathtracer-restir-gi,
                        pathtracer-multicam-rl, p22-two-process-ipc, nav2-closed-loop.

Options:
  --only G1,G2,...      Run only the specified comma-separated gate names.
  --list                Print all registered gates, tiers, and expected PASS markers.
  --dry-run             Print the selected execution plan without running gates.
  --continue-on-error   Continue running remaining gates after a failure.
  --log-dir DIR         Directory for per-gate logs and receipt JSON (default: temp dir).
  --json-summary PATH   Also write the structured JSON summary receipt to PATH.
  --check-baseline      Validate the generated receipt against ci/rx7800xt-regression-baseline.json.
  --baseline PATH       Custom baseline JSON path (implies --check-baseline).
  -h, --help            Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --offline)
      PROFILE="offline"
      shift
      ;;
    --quick)
      PROFILE="quick"
      shift
      ;;
    --full)
      PROFILE="full"
      shift
      ;;
    --only)
      [[ $# -ge 2 ]] || { echo "--only requires a comma-separated gate list" >&2; exit 2; }
      ONLY_GATES="$2"
      shift 2
      ;;
    --list)
      LIST_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --continue-on-error)
      CONTINUE_ON_ERROR=1
      shift
      ;;
    --log-dir)
      [[ $# -ge 2 ]] || { echo "--log-dir requires a directory path" >&2; exit 2; }
      LOG_DIR="$2"
      shift 2
      ;;
    --json-summary)
      [[ $# -ge 2 ]] || { echo "--json-summary requires a file path" >&2; exit 2; }
      JSON_SUMMARY="$2"
      shift 2
      ;;
    --check-baseline)
      CHECK_BASELINE=1
      shift
      ;;
    --baseline)
      [[ $# -ge 2 ]] || { echo "--baseline requires a file path" >&2; exit 2; }
      CHECK_BASELINE=1
      BASELINE_PATH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# Registry order (tab-delimited so regexes may safely contain '|'):
#   name<TAB>tier<TAB>marker_regex<TAB>command
TAB=$'\t'
GATES=(
  "static-audit${TAB}offline${TAB}STATIC_AUDIT=PASS${TAB}PYTHONDONTWRITEBYTECODE=1 bash \"$ROOT/scripts/static-audit.sh\""
  "pytest${TAB}offline${TAB}[0-9]+ passed${TAB}PYTHONPATH=\"$ROOT\" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider -q \"$ROOT/tests\""
  "zluda-patches${TAB}offline${TAB}ZLUDA_PATCH_SERIES_(VERIFY|STRUCTURAL)=PASS${TAB}bash \"$ROOT/scripts/verify-zluda-upstream-patch-series.sh\""
  "doctor-json${TAB}offline${TAB}\"bridge_version\"${TAB}bash \"$ROOT/isaac-sim.compatibility_check.sh\" --json"
  "kitless-pathtracer${TAB}quick${TAB}ISAACLAB_RADEON_PATHTRACER_VERIFY=PASS${TAB}bash \"$ROOT/scripts/run-isaaclab-radeon.sh\" --verify-pathtracer"
  "pathtracer-v73-kitless-v2${TAB}quick${TAB}PATHTRACER_V73_KITLESS_V2=PASS${TAB}bash \"$ROOT/scripts/run-isaaclab-radeon.sh\" python \"$ROOT/scripts/probe-pathtracer-v73-and-kitless-v2.py\""
  "pathtracer-v73-adversarial${TAB}quick${TAB}PATHTRACER_V73_ADVERSARIAL=PASS${TAB}bash \"$ROOT/scripts/run-isaaclab-radeon.sh\" python \"$ROOT/scripts/probe-pathtracer-v73-adversarial.py\""
  "isaaclab-cuda-graph${TAB}quick${TAB}ISAACLAB_RADEON_VERIFY=PASS${TAB}bash \"$ROOT/scripts/run-isaaclab-radeon.sh\" --verify"
  "physx-mesh-collisions${TAB}quick${TAB}PHYSX_MESH_SUITE=.*\"all_pass\": true${TAB}bash \"$ROOT/python.sh\" -B \"$ROOT/scripts/probe-zluda-physx-mesh-collisions.py\""
  "physx-gpu-cpu-parity${TAB}quick${TAB}PHYSX_GPU_CPU_PARITY=.*\"all_pass\": true${TAB}bash \"$ROOT/python.sh\" -B \"$ROOT/scripts/probe-physx-gpu-vs-cpu-parity.py\""
  "pathtracer-v72${TAB}quick${TAB}\"status\": \"PASS\"${TAB}bash \"$ROOT/python.sh\" -B \"$ROOT/scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py\""
  "official-compat${TAB}full${TAB}OFFICIAL_COMPAT_SUITE=.*\"all_pass\":true${TAB}bash \"$ROOT/scripts/probe-official-compat-suite.sh\""
  "storm-visual-fidelity${TAB}full${TAB}RADEON_VISUAL_FIDELITY=.*\"all_pass\": true${TAB}bash \"$ROOT/scripts/run-radeon-visual-fidelity.sh\""
  "pathtracer-restir-gi${TAB}full${TAB}RESTIR_GI_SPATIAL_BENCH=.*\"all_pass\": true${TAB}bash \"$ROOT/python.sh\" -B \"$ROOT/scripts/probe-radeon-pathtracer-restir-gi-spatial.py\""
  "pathtracer-multicam-rl${TAB}full${TAB}RADEON_MULTICAM_ZEROCOPY_RL=.*\"all_pass\": true${TAB}bash \"$ROOT/python.sh\" -B \"$ROOT/scripts/probe-radeon-pathtracer-multicam-zerocopy-rl.py\""
  "p22-two-process-ipc${TAB}full${TAB}P22_TWO_PROCESS_VULKAN_ROS_IPC=.*\"all_pass\":true${TAB}bash \"$ROOT/scripts/run-p22-two-process-ipc.sh\" \"\$LOG_DIR/p22-two-process-ipc-inner.log\""
  "nav2-closed-loop${TAB}full${TAB}NAV2_CLOSED_LOOP_PROBE=.*\"nav2_closed_loop_pass\": true${TAB}bash \"$ROOT/python.sh\" -B \"$ROOT/scripts/probe-nav2-closed-loop-radeon.py\""
)

if (( LIST_ONLY == 1 )); then
  printf '%-24s %-9s %s\n' "GATE" "TIER" "MARKER_REGEX"
  printf '%-24s %-9s %s\n' "------------------------" "---------" "----------------------------------------------"
  for entry in "${GATES[@]}"; do
    IFS=$'\t' read -r name tier marker _cmd <<<"$entry"
    printf '%-24s %-9s %s\n' "$name" "$tier" "$marker"
  done
  exit 0
fi

gate_in_profile() {
  local tier="$1"
  case "$PROFILE" in
    offline) [[ "$tier" == "offline" ]] ;;
    quick) [[ "$tier" == "offline" || "$tier" == "quick" ]] ;;
    full) [[ "$tier" == "offline" || "$tier" == "quick" || "$tier" == "full" ]] ;;
    *) return 1 ;;
  esac
}

SELECTED=()
if [[ -n "$ONLY_GATES" ]]; then
  IFS=',' read -r -a req_names <<<"$ONLY_GATES"
  for req in "${req_names[@]}"; do
    found=0
    for entry in "${GATES[@]}"; do
      IFS=$'\t' read -r name _rest <<<"$entry"
      if [[ "$name" == "$req" ]]; then
        SELECTED+=("$entry")
        found=1
        break
      fi
    done
    if (( found == 0 )); then
      echo "Unknown gate name in --only: $req (run with --list to inspect gates)" >&2
      exit 2
    fi
  done
else
  for entry in "${GATES[@]}"; do
    IFS=$'\t' read -r _name tier _rest <<<"$entry"
    if gate_in_profile "$tier"; then
      SELECTED+=("$entry")
    fi
  done
fi

if (( ${#SELECTED[@]} == 0 )); then
  echo "No gates selected." >&2
  exit 2
fi

if (( DRY_RUN == 1 )); then
  echo "=== Radeon Regression Suite Plan (profile=${PROFILE}, count=${#SELECTED[@]}) ==="
  for entry in "${SELECTED[@]}"; do
    IFS=$'\t' read -r name tier marker cmd <<<"$entry"
    printf '  - %-24s [%-7s] marker=/%s/\n    cmd: %s\n' "$name" "$tier" "$marker" "$cmd"
  done
  echo "RADEON_REGRESSION_SUITE_PLAN=OK count=${#SELECTED[@]}"
  exit 0
fi

if [[ -z "$LOG_DIR" ]]; then
  LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/radeon-regression-suite.XXXXXX")"
else
  mkdir -p "$LOG_DIR"
fi

RESULTS_TSV="$LOG_DIR/results.tsv"
: > "$RESULTS_TSV"

GIT_SHA="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_SHORT="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BRIDGE_VER="$(tr -d '\r\n' < "$ROOT/VERSION" 2>/dev/null || echo unknown)"

echo "=== isaac-radeon-bridge Integrated Regression Suite ==="
echo "Profile    : $PROFILE (${#SELECTED[@]} gates)"
echo "Bridge     : v${BRIDGE_VER} @ ${GIT_SHORT}"
echo "Log dir    : $LOG_DIR"
echo "Fail-fast  : $([[ $CONTINUE_ON_ERROR -eq 0 ]] && echo enabled || echo disabled)"
echo ""

OVERALL_FAIL=0
PASSED_COUNT=0
FAILED_COUNT=0
SKIPPED_COUNT=0
SUITE_T0="$(date +%s)"

for entry in "${SELECTED[@]}"; do
  IFS=$'\t' read -r name tier marker cmd <<<"$entry"
  if (( OVERALL_FAIL == 1 && CONTINUE_ON_ERROR == 0 )); then
    SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$tier" "SKIPPED" "-1" "0" "false" "" >> "$RESULTS_TSV"
    continue
  fi

  log_file="$LOG_DIR/${name}.log"
  printf '[RUN ] %-24s (%s) ...\n' "$name" "$tier"
  t0="$(date +%s)"
  set +e
  ( cd "$ROOT" && eval "$cmd" ) >"$log_file" 2>&1
  rc=$?
  set -e
  t1="$(date +%s)"
  dur=$((t1 - t0))

  marker_ok="false"
  if grep -Eq "$marker" "$log_file"; then
    marker_ok="true"
  fi

  if [[ $rc -eq 0 && "$marker_ok" == "true" ]]; then
    status="PASS"
    PASSED_COUNT=$((PASSED_COUNT + 1))
    printf '[PASS] %-24s (%ss)\n' "$name" "$dur"
  else
    status="FAIL"
    FAILED_COUNT=$((FAILED_COUNT + 1))
    OVERALL_FAIL=1
    printf '[FAIL] %-24s (%ss, rc=%s, marker_ok=%s, log=%s)\n' "$name" "$dur" "$rc" "$marker_ok" "$log_file"
    echo "       --- tail of $log_file ---"
    tail -n 15 "$log_file" | sed 's/^/       | /'
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$tier" "$status" "$rc" "$dur" "$marker_ok" "$log_file" >> "$RESULTS_TSV"
done

SUITE_T1="$(date +%s)"
SUITE_DUR=$((SUITE_T1 - SUITE_T0))
OVERALL_STATUS="PASS"
if (( OVERALL_FAIL != 0 )); then
  OVERALL_STATUS="FAIL"
fi

DOCTOR_JSON="$LOG_DIR/doctor.json"
bash "$ROOT/isaac-sim.compatibility_check.sh" --json >"$DOCTOR_JSON" 2>/dev/null || echo "{}" >"$DOCTOR_JSON"

RECEIPT_JSON="$LOG_DIR/summary.json"
python3 - "$RESULTS_TSV" "$DOCTOR_JSON" "$RECEIPT_JSON" "$PROFILE" "$GIT_SHA" "$BRIDGE_VER" "$OVERALL_STATUS" "$SUITE_DUR" <<'PY'
import json, platform, sys
from datetime import datetime, timezone

tsv_path, doctor_path, out_path, profile, git_sha, bridge_ver, overall, dur_s = sys.argv[1:]
try:
    doctor = json.loads(open(doctor_path, encoding="utf-8").read())
except Exception:
    doctor = {}

gates = []
with open(tsv_path, encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 7:
            continue
        gates.append({
            "name": parts[0],
            "tier": parts[1],
            "status": parts[2],
            "exit_code": int(parts[3]),
            "duration_s": int(parts[4]),
            "marker_matched": parts[5] == "true",
            "log_file": parts[6] or None,
        })

summary = {
    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "bridge_version": bridge_ver,
    "git_sha": git_sha,
    "profile": profile,
    "overall": overall,
    "duration_s": int(dur_s),
    "hostname": platform.node(),
    "kernel": platform.release(),
    "gpus": doctor.get("gpus", []),
    "mesa_version": doctor.get("mesa_version"),
    "rocm_version": doctor.get("rocm_version"),
    "passed": sum(1 for g in gates if g["status"] == "PASS"),
    "failed": sum(1 for g in gates if g["status"] == "FAIL"),
    "skipped": sum(1 for g in gates if g["status"] == "SKIPPED"),
    "gates": gates,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
    f.write("\n")
PY

if [[ -n "$JSON_SUMMARY" ]]; then
  mkdir -p "$(dirname "$JSON_SUMMARY")"
  cp "$RECEIPT_JSON" "$JSON_SUMMARY"
fi

if (( CHECK_BASELINE == 1 )); then
  guard_args=(python3 "$ROOT/scripts/check-regression-receipt.py" "$RECEIPT_JSON" --expected-sha "$GIT_SHA")
  if [[ -z "$ONLY_GATES" ]]; then
    guard_args+=(--expected-profile "$PROFILE")
  else
    guard_args+=(--no-baseline)
  fi
  if [[ -n "$BASELINE_PATH" && -z "$ONLY_GATES" ]]; then
    guard_args+=(--baseline "$BASELINE_PATH")
  fi
  if ! "${guard_args[@]}"; then
    OVERALL_STATUS="FAIL"
  fi
fi

echo ""
echo "=== Summary: passed=${PASSED_COUNT} failed=${FAILED_COUNT} skipped=${SKIPPED_COUNT} total_s=${SUITE_DUR} ==="
echo "Receipt JSON: $RECEIPT_JSON"
echo "RADEON_REGRESSION_SUITE=${OVERALL_STATUS}"

[[ "$OVERALL_STATUS" == "PASS" ]]
