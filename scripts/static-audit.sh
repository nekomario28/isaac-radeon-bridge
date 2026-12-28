#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
TMP="$(mktemp -d)"
PROVIDER_DUMMY="$ROOT/extensions/isaac.radeon.primdata.cpu/bin/libisaac.radeon.primdata.cpu.plugin.so"
PROVIDER_DUMMY_CREATED=0
cleanup_static_audit() {
  rm -rf "$TMP"
  if [[ "$PROVIDER_DUMMY_CREATED" -eq 1 ]]; then
    rm -f "$PROVIDER_DUMMY"
  fi
}
trap cleanup_static_audit EXIT

audit_run() {
  local seconds="${1:?timeout seconds required}"
  shift
  if command -v timeout >/dev/null 2>&1; then
    timeout --foreground "${seconds}s" "$@"
  else
    "$@"
  fi
}

echo "=== Kit app extension-id lint ==="
python3 "$ROOT/scripts/lint-kit-app-ids.py" "$ROOT"

echo "=== bash syntax ==="
while IFS= read -r -d '' f; do
  bash -n "$f"
done < <(find "$ROOT/scripts" -type f -name '*.sh' -print0 | sort -z)

echo "=== python syntax ==="
python3 - "$ROOT" <<'PY_STATIC'
import sys
from pathlib import Path
root = Path(sys.argv[1])
for p in sorted(root.rglob("*.py")):
    if any(part in {"_deps", "build", "results", ".runtime", ".dev-runs", ".git"} for part in p.parts):
        continue
    compile(p.read_text(encoding="utf-8"), str(p), "exec")
PY_STATIC

echo "=== .kit TOML syntax ==="
python3 - "$ROOT" <<'PY_TOML'
import sys, tomllib
from pathlib import Path
root = Path(sys.argv[1])
for p in sorted((root / "apps").glob("*.kit")):
    tomllib.loads(p.read_text(encoding="utf-8"))
PY_TOML

echo "=== JSON syntax ==="
python3 - "$ROOT" <<'PY_JSON'
import json, sys
from pathlib import Path
root=Path(sys.argv[1])
for p in root.rglob("*.json"):
    if "results" in p.parts or "_deps" in p.parts or "build" in p.parts:
        continue
    json.loads(p.read_text(encoding="utf-8"))
PY_JSON


echo "=== generated artifact hygiene ==="
python3 - "$ROOT" <<'PY_ARTIFACT_HYGIENE'
import sys
from pathlib import Path
root = Path(sys.argv[1])
bad=[]
for p in root.rglob("*"):
    if not p.is_file():
        continue
    rel=p.relative_to(root)
    if "_deps" in rel.parts or "build" in rel.parts or "results" in rel.parts or ".runtime" in rel.parts or ".dev-runs" in rel.parts:
        continue
    if "__pycache__" in rel.parts or p.suffix == ".pyc":
        bad.append(str(rel))
        continue
    if p.suffix == ".png" and rel.parts[:2] == ("docs", "assets"):
        continue
    if p.suffix in {".log", ".png"}:
        bad.append(str(rel))
        continue
    if ".so" in p.name and "extensions" in rel.parts and "bin" in rel.parts:
        bad.append(str(rel))
if bad:
    raise SystemExit("generated artifacts in source tree: " + ", ".join(sorted(bad)))
PY_ARTIFACT_HYGIENE

echo "=== leading backslash regression ==="
python3 - "$ROOT" <<'PY_LEADING'
import sys
from pathlib import Path
root = Path(sys.argv[1])
bad = []
for p in root.rglob("*"):
    if any(part in {"_deps", "build", "results", ".runtime", ".dev-runs", ".git"} for part in p.parts):
        continue
    if p.is_file():
        with p.open("rb") as fh:
            if fh.read(2) == b"\\\n":
                bad.append(str(p.relative_to(root)))
if bad:
    raise SystemExit("files start with literal backslash-newline: " + ", ".join(bad))
PY_LEADING

echo "=== package path hygiene ==="
python3 - "$ROOT" <<'PY_PACKAGE'
import sys
from pathlib import Path
root = Path(sys.argv[1])
bad = []
for init in (root / "experiments").glob("*/__init__.py"):
    if "-" in init.parent.name:
        bad.append(init.parent)
if bad:
    raise SystemExit("Python package directory contains a hyphen: " + ", ".join(map(str, bad)))
PY_PACKAGE

echo "=== stale RX 7800 hard-code check ==="
if grep -RIn --include='run-*.sh' '1002:747e!' "$ROOT/scripts" | grep -v 'common-env.sh'; then
  echo "ERROR: launcher hard-codes RX 7800 XT selection" >&2
  exit 12
fi

echo "=== quit/capture/raycast guardrails ==="
python3 - "$ROOT" <<'PY_GUARDS'
import sys
from pathlib import Path
root = Path(sys.argv[1])
viewport = (root / "scripts/probe-pxr-viewport.py").read_text()
png = (root / "experiments/sensory_lite/png_lite.py").read_text()
physx = (root / "scripts/probe-lowlevel-physx.py").read_text()
loader = (root / "experiments/null-hydra-delegate/plugin_loader.cpp").read_text()
assert "target.unlink(missing_ok=True)" in viewport
assert "inspect_png" in viewport
assert "PNG_SIGNATURE" in png and "IHDR" in png and "IDAT" in png
assert "CRC mismatch" in png and "sample_red_dominant" in png
assert "next_viewport_frame_async" in viewport
assert "frame_viewport_prims" in viewport and "scene_authored" in viewport
assert "capture_non_uniform" in viewport and "capture_has_authored_red" in viewport and "asyncio.wait_for" in viewport
assert "attached_stage" in physx and "PhysX attach_stage returned false" in physx
assert "sim.attach_stage" in physx and "sim.simulate" in physx and "sim.fetch_results" in physx
assert "raycast_closest" in physx and "expected_distance_about_4m" in physx
core_probe = (root / "scripts/probe-extension-graph.py").read_text()
assert "extension_enumeration_error" in core_probe
assert "renderer_is_pxr" in core_probe and "storm_selected" in core_probe
assert "multitick_off" in core_probe
assert "GetPluginWithName" in core_probe and "storm_plug_loaded" in core_probe
assert "GetOrCreateRendererPlugin" in loader
assert "CreateRenderDelegate" in loader
assert "gpuEnabled : {false, true}" in loader or "{false, true}" in loader
plugin_cpp = (root / "experiments/null-hydra-delegate/rendererPlugin.cpp").read_text()
plugin_cmake = (root / "experiments/null-hydra-delegate/CMakeLists.txt").read_text()
assert "PXR_NAMESPACE_USING_DIRECTIVE" in plugin_cpp
assert "TF_REGISTRY_FUNCTION(TfType)" in plugin_cpp
for macro in ("MFB_PACKAGE_NAME", "MFB_ALT_PACKAGE_NAME", "MFB_PACKAGE_MODULE"):
    assert macro in plugin_cmake
PY_GUARDS


echo "=== profile/marker/classifier consistency ==="
python3 - "$ROOT" <<'PY_GATE_MAP'
import ast, re, sys
from pathlib import Path
root=Path(sys.argv[1])
source=(root/"scripts/classify-first-failure.py").read_text()
tree=ast.parse(source)
expected=None
markers=None
for node in tree.body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "EXPECTED_MARKER_BY_PROFILE":
                expected=ast.literal_eval(node.value)
            if isinstance(target, ast.Name) and target.id == "markers":
                # markers contains calls; preserve keys only.
                markers={k.value for k in node.value.keys if isinstance(k, ast.Constant)}
assert isinstance(expected, dict), "classifier EXPECTED_MARKER_BY_PROFILE not found"
assert isinstance(markers, set), "classifier markers map not found"

runner_profiles={}
for p in sorted((root/"scripts").glob("run-*.sh")):
    text=p.read_text()
    found=re.findall(r'echo "PROFILE=([A-Za-z0-9_.-]+)"', text)
    if found:
        if len(set(found)) != 1:
            raise SystemExit(f"ambiguous PROFILE in {p.name}: {found}")
        runner_profiles[p.name]=found[0]

# This gate audits classify-first-failure.py ownership only. Newer phase runners
# (P10+) and experimental lanes intentionally use dedicated classifiers, so their
# PROFILE values must not be forced into this legacy/general classifier map.
# Precache uses PROFILE=precache-${PROFILE} dynamically and aliases emit none.
profile_runners={}
for name, profile in runner_profiles.items():
    profile_runners.setdefault(profile, []).append(name)
missing=[profile for profile in expected if profile not in profile_runners]
ambiguous={profile: names for profile, names in profile_runners.items()
           if profile in expected and len(names) != 1}
if missing:
    raise SystemExit(f"classifier profile has no runner: {missing}")
if ambiguous:
    raise SystemExit(f"classifier profile has ambiguous runners: {ambiguous}")
unknown_marker=[(profile, key) for profile, key in expected.items() if key not in markers]
if unknown_marker:
    raise SystemExit(f"classifier expected marker key is undefined: {unknown_marker}")

required_profiles={
    "storm-core", "storm-window", "physx-minimal", "isaac-base-compat",
    "isaac-base-direct-pxr", "sensory-base", "native-sensor-binding",
    "cpu-provider-import", "cpu-provider-raycast", "cpu-provider-physx-coexist",
}
if set(expected) != required_profiles:
    raise SystemExit(f"unexpected classifier profile set: {set(expected) ^ required_profiles}")
PY_GATE_MAP

echo "=== structured marker flush guard ==="
python3 - "$ROOT" <<'PY_FLUSH'
import sys
from pathlib import Path
root=Path(sys.argv[1])
pairs={
 "probe-extension-graph.py":"PXR_CORE_PROBE",
 "probe-pxr-viewport.py":"PXR_VIEWPORT_PROBE",
 "probe-lowlevel-physx.py":"LOWLEVEL_PHYSX_PROBE",
 "probe-sensory-stack.py":"SENSORY_PROBE_JSON",
 "probe-base-compat.py":"BASE_COMPAT_PROBE",
 "probe-native-sensor-binding.py":"NATIVE_SENSOR_BINDING_PROBE",
 "probe-cpu-provider-import.py":"CPU_PRIMDATA_PROVIDER_PROBE",
 "probe-cpu-provider-raycast.py":"CPU_PROVIDER_RAYCAST_PROBE",
 "probe-cpu-provider-physx-coexist.py":"CPU_PROVIDER_PHYSX_COEXIST_PROBE",
}
for name, marker in pairs.items():
    text=(root/"scripts"/name).read_text()
    lines=[line for line in text.splitlines() if f'print("{marker}=' in line]
    if not lines or any("flush=True" not in line for line in lines):
        raise SystemExit(f"structured marker is not flushed: {name} {marker}")
PY_FLUSH

echo "=== no duplicate .kit app content ==="
python3 - "$ROOT" <<'PY_KIT_DUP'
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
seen = {}
dups = []
for p in sorted((root / "apps").glob("*.kit")):
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h in seen:
        dups.append((seen[h], str(p.relative_to(root))))
    else:
        seen[h] = str(p.relative_to(root))
if dups:
    raise SystemExit("duplicate .kit content: " + repr(dups))
PY_KIT_DUP

echo "=== official precache CLI guard ==="
grep -q -- '--ext-precache-mode' "$ROOT/scripts/run-precache.sh"
grep -q 'isaac_radeon_process_timeout_args' "$ROOT/scripts/run-precache.sh"
if grep -q -- '/app/extensions/precacheMode=true' "$ROOT/scripts/run-precache.sh"; then
  echo "legacy precache setting still present" >&2
  exit 13
fi

echo "=== runner watchdog/footer guard ==="
for f in \
  run-storm-core.sh run-storm-window.sh run-physx-minimal.sh \
  run-storm-compat.sh run-storm-direct.sh run-sensory-probe.sh \
  run-native-sensor-binding.sh run-cpu-provider-import.sh run-cpu-provider-raycast.sh
do
  grep -q 'isaac_radeon_timeout_args' "$ROOT/scripts/$f"
  grep -q 'isaac_radeon_process_timeout_args' "$ROOT/scripts/$f"
  grep -q 'ISAAC_RADEON_PROCESS_TIMEOUT_CMD' "$ROOT/scripts/$f"
  grep -q 'isaac_radeon_runner_footer' "$ROOT/scripts/$f"
done

echo "=== Vulkan device selector shell tests ==="
SELECT_BIN="$TMP/select-bin"
mkdir -p "$SELECT_BIN"
cat > "$SELECT_BIN/lspci" <<'SELECT_LSPCI'
#!/usr/bin/env bash
printf '%s\n' "${FAKE_LSPCI_OUTPUT:-}"
SELECT_LSPCI
chmod +x "$SELECT_BIN/lspci"

selector_case() {
  local initial="$1" pci_output="$2" expected="$3"
  PATH="$SELECT_BIN:$PATH" \
  MESA_VK_DEVICE_SELECT="$initial" \
  FAKE_LSPCI_OUTPUT="$pci_output" \
  EXPECTED_SELECTOR="$expected" \
  bash -c '
    set -euo pipefail
    source "$1/scripts/common-env.sh"
    isaac_radeon_select_vulkan_device >/dev/null
    actual="${MESA_VK_DEVICE_SELECT:-}"
    [[ "$actual" == "$EXPECTED_SELECTOR" ]] || {
      echo "selector mismatch: expected=$EXPECTED_SELECTOR actual=$actual" >&2
      exit 1
    }
  ' _ "$ROOT"
}
selector_case '1002:747e!' '' ''
selector_case '1002:747e' '' ''
selector_case '' '03:00.0 VGA compatible controller [0300]: AMD device [1002:747e]' '1002:747e!'
selector_case '1002:13c0!' '' '1002:13c0!'

echo "=== fake Kit runner wiring ==="
export ISAAC_RADEON_RUNTIME_ROOT="$TMP/runtime"
FAKE_ISAAC="$TMP/fake isaac"
mkdir -p "$FAKE_ISAAC/kit" "$FAKE_ISAAC/exts" "$FAKE_ISAAC/extscache" "$FAKE_ISAAC/apps"
cat > "$FAKE_ISAAC/kit/kit" <<'FAKE_KIT'
#!/usr/bin/env bash
printf 'FAKE_KIT_ARG=%s\n' "$@"
exit "${FAKE_KIT_EXIT:-0}"
FAKE_KIT
chmod +x "$FAKE_ISAAC/kit/kit"

check_fake_runner() {
  local script="$1" profile="$2" probe="$3"
  local log="$TMP/${script%.sh}.log"
  ISAAC_RADEON_PROCESS_TIMEOUT_S=5 \
  ISAAC_RADEON_TIMEOUT_MS=1000 \
    "$ROOT/scripts/$script" "$FAKE_ISAAC" "$log" >/dev/null
  grep -Fq "PROFILE=$profile" "$log"
  grep -Fq 'FAKE_KIT_ARG=--exec' "$log"
  grep -Fq "FAKE_KIT_ARG=$ROOT/scripts/$probe" "$log"
  grep -Fq 'RUNNER_EXIT_CODE=0' "$log"
}

check_fake_runner run-storm-core.sh storm-core probe-extension-graph.py
check_fake_runner run-storm-window.sh storm-window probe-pxr-viewport.py
check_fake_runner run-physx-minimal.sh physx-minimal probe-lowlevel-physx.py
check_fake_runner run-storm-compat.sh isaac-base-compat probe-base-compat.py
check_fake_runner run-storm-direct.sh isaac-base-direct-pxr probe-base-compat.py
check_fake_runner run-sensory-probe.sh sensory-base probe-sensory-stack.py
check_fake_runner run-native-sensor-binding.sh native-sensor-binding probe-native-sensor-binding.py

# Provider launchers must fail closed before a plugin exists, then forward the
# project extension folder and probe script correctly once a plugin is present.
if [[ ! -e "$PROVIDER_DUMMY" ]]; then
  for provider_runner in run-cpu-provider-import.sh run-cpu-provider-raycast.sh; do
    set +e
    "$ROOT/scripts/$provider_runner" "$FAKE_ISAAC" "$TMP/${provider_runner%.sh}-unbuilt.log" >/dev/null 2>&1
    provider_unbuilt_rc=$?
    set -e
    [[ "$provider_unbuilt_rc" -eq 3 ]]
  done

  mkdir -p "$(dirname "$PROVIDER_DUMMY")"
  : > "$PROVIDER_DUMMY"
  PROVIDER_DUMMY_CREATED=1
fi

check_fake_runner run-cpu-provider-import.sh cpu-provider-import probe-cpu-provider-import.py
IMPORT_PROVIDER_LOG="$TMP/run-cpu-provider-import.log"
grep -Fq 'FAKE_KIT_ARG=--ext-folder' "$IMPORT_PROVIDER_LOG"
grep -Fq "FAKE_KIT_ARG=$ROOT/extensions" "$IMPORT_PROVIDER_LOG"

check_fake_runner run-cpu-provider-raycast.sh cpu-provider-raycast probe-cpu-provider-raycast.py
RAYCAST_PROVIDER_LOG="$TMP/run-cpu-provider-raycast.log"
grep -Fq 'FAKE_KIT_ARG=--ext-folder' "$RAYCAST_PROVIDER_LOG"
grep -Fq "FAKE_KIT_ARG=$ROOT/extensions" "$RAYCAST_PROVIDER_LOG"

if [[ "$PROVIDER_DUMMY_CREATED" -eq 1 ]]; then
  rm -f "$PROVIDER_DUMMY"
  PROVIDER_DUMMY_CREATED=0
fi

PRECACHE_LOG="$TMP/precache.log"
ISAAC_RADEON_PROCESS_TIMEOUT_S=5 \
  "$ROOT/scripts/run-precache.sh" "$FAKE_ISAAC" storm-core "$PRECACHE_LOG" >/dev/null
grep -Fq 'FAKE_KIT_ARG=--ext-precache-mode' "$PRECACHE_LOG"
grep -Fq 'RUNNER_EXIT_CODE=0' "$PRECACHE_LOG"

FAIL_LOG="$TMP/fake-fail.log"
set +e
FAKE_KIT_EXIT=7 ISAAC_RADEON_PROCESS_TIMEOUT_S=5 \
  "$ROOT/scripts/run-storm-core.sh" "$FAKE_ISAAC" "$FAIL_LOG" >/dev/null
fake_rc=$?
set -e
[[ "$fake_rc" -eq 7 ]]
grep -Fq 'RUNNER_EXIT_CODE=7' "$FAIL_LOG"

if command -v timeout >/dev/null 2>&1; then
  cat > "$FAKE_ISAAC/kit/kit" <<'FAKE_SLOW_KIT'
#!/usr/bin/env bash
sleep 2
FAKE_SLOW_KIT
  chmod +x "$FAKE_ISAAC/kit/kit"
  TIMEOUT_LOG="$TMP/fake-timeout.log"
  set +e
  ISAAC_RADEON_PROCESS_TIMEOUT_S=0.1 \
    "$ROOT/scripts/run-storm-core.sh" "$FAKE_ISAAC" "$TIMEOUT_LOG" >/dev/null 2>&1
  timeout_rc=$?
  set -e
  [[ "$timeout_rc" -eq 124 ]]
  grep -Fq 'RUNNER_EXIT_CODE=124' "$TIMEOUT_LOG"
fi

echo "=== executable permission guard ==="
while IFS= read -r -d '' f; do
  [[ -x "$f" ]] || { echo "not executable: $f" >&2; exit 14; }
done < <(find "$ROOT/scripts" -type f -name '*.sh' -print0)

echo "=== optional CPU renderer discovery guard ==="
grep -q 'libusd_hdEmbree.so' "$ROOT/scripts/audit-usd-runtime.py"
grep -q 'embree_cpu_candidate_count' "$ROOT/scripts/audit-usd-runtime.py"

echo "=== native audit safety guard ==="
grep -q 'strong_unresolved_sonames' "$ROOT/scripts/audit-native-deps.py"
grep -q 'system_soname_index_available' "$ROOT/scripts/audit-native-deps.py"
grep -q 'ThreadPoolExecutor' "$ROOT/scripts/audit-native-deps.py"

echo "=== offline audit wiring ==="
grep -q 'audit-native-deps.py' "$ROOT/scripts/run-offline-audit.sh"
grep -q 'audit-extension-manifests.py' "$ROOT/scripts/run-offline-audit.sh"
grep -q 'audit-kit-app.py' "$ROOT/scripts/run-offline-audit.sh"
grep -q 'compare-kit-profiles.py' "$ROOT/scripts/run-offline-audit.sh"
grep -q 'summarize-offline-audit.py' "$ROOT/scripts/run-offline-audit.sh"
grep -q 'audit-pinned-sensor-source.py' "$ROOT/scripts/run-offline-audit.sh"
if grep -q 'OFFLINE_AUDIT=PASS' "$ROOT/scripts/run-offline-audit.sh"; then
  echo 'offline audit must not claim unconditional PASS' >&2
  exit 16
fi

echo "=== sensory fallback contract guard ==="
grep -q 'raycast_all' "$ROOT/experiments/sensory_lite/raycast_lite.py"
grep -q 'ignore_prefixes' "$ROOT/experiments/sensory_lite/acoustic_lite.py"
grep -q 'Multiple samples at the exact same location' "$ROOT/experiments/sensory_lite/field_sensor.py"
grep -q 'def to_dict' "$ROOT/experiments/sensory_lite/sensory_frame.py"





echo "=== pinned Isaac 6.0.1 provider source guard ==="
grep -q '987015050efebfd0cd5d3736ae47fffe5adee308' "$ROOT/scripts/prepare-provider-source.sh"
grep -q 'isaacsim.sensors.experimental.physics' "$ROOT/scripts/prepare-provider-source.sh"
grep -q 'refusing unexpected existing origin' "$ROOT/scripts/prepare-provider-source.sh"
grep -q 'pinned source worktree is dirty' "$ROOT/scripts/prepare-provider-source.sh"
grep -q 'pinned source HEAD mismatch' "$ROOT/scripts/prepare-provider-source.sh"
grep -q 'ISAAC_SOURCE_ROOT' "$ROOT/extensions/isaac.radeon.primdata.cpu/CMakeLists.txt"


echo "=== third-party source attribution guard ==="
python3 - "$ROOT" <<'PY_THIRD_PARTY'
import sys
from pathlib import Path
root=Path(sys.argv[1])
commit="987015050efebfd0cd5d3736ae47fffe5adee308"
for rel in (
    "tests/fake_provider_sdk/isaacsim/core/experimental/prims/IPrimDataReader.h",
    "tests/fake_provider_sdk/isaacsim/core/experimental/prims/IPrimDataReaderManager.h",
):
    text=(root/rel).read_text()
    assert "SPDX-License-Identifier: Apache-2.0" in text
    assert commit in text
notice=(root/"docs/THIRD_PARTY_SOURCE_NOTES.md").read_text()
assert commit in notice
assert "not redistributed" in notice.lower()
PY_THIRD_PARTY


echo "=== provider SDK symlink/override discovery ==="
PROVIDER_SDK_FAKE="$TMP/provider-sdk-fake"
mkdir -p \
  "$PROVIDER_SDK_FAKE/kit/include/carb" \
  "$PROVIDER_SDK_FAKE/kit/lib" \
  "$PROVIDER_SDK_FAKE/exts/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims"
: > "$PROVIDER_SDK_FAKE/kit/include/carb/PluginUtils.h"
: > "$PROVIDER_SDK_FAKE/kit/lib/libcarb-real.so"
ln -s libcarb-real.so "$PROVIDER_SDK_FAKE/kit/lib/libcarb.so"
: > "$PROVIDER_SDK_FAKE/exts/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims/IPrimDataReader.h"
: > "$PROVIDER_SDK_FAKE/exts/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims/IPrimDataReaderManager.h"
"$ROOT/scripts/probe-provider-sdk.sh" "$PROVIDER_SDK_FAKE" > "$TMP/provider-sdk-symlink.out"
grep -Fq "PROVIDER_SDK_CARB_LIBRARY=$PROVIDER_SDK_FAKE/kit/lib/libcarb.so" "$TMP/provider-sdk-symlink.out"
grep -Fq 'PROVIDER_SDK_HEADERS=PASS' "$TMP/provider-sdk-symlink.out"

PROVIDER_OVERRIDE_INC="$TMP/provider-sdk-override/include"
PROVIDER_OVERRIDE_LIB="$TMP/provider-sdk-override/lib/libcarb.so"
mkdir -p "$PROVIDER_OVERRIDE_INC/carb" "$(dirname "$PROVIDER_OVERRIDE_LIB")"
: > "$PROVIDER_OVERRIDE_INC/carb/PluginUtils.h"
: > "$PROVIDER_OVERRIDE_LIB"
ISAAC_CARB_INCLUDE_OVERRIDE="$PROVIDER_OVERRIDE_INC" \
ISAAC_CARB_LIBRARY="$PROVIDER_OVERRIDE_LIB" \
  "$ROOT/scripts/probe-provider-sdk.sh" "$PROVIDER_SDK_FAKE" > "$TMP/provider-sdk-override.out"
grep -Fq "PROVIDER_SDK_CARB=$PROVIDER_OVERRIDE_INC/carb/PluginUtils.h" "$TMP/provider-sdk-override.out"
grep -Fq "PROVIDER_SDK_CARB_LIBRARY=$PROVIDER_OVERRIDE_LIB" "$TMP/provider-sdk-override.out"

echo "=== provider build-helper override forwarding ==="
python3 - "$ROOT" <<'PY_PROVIDER_BUILD_HELPER'
import sys
from pathlib import Path
root=Path(sys.argv[1])
text=(root/"scripts/build-cpu-provider.sh").read_text()
for token in (
    'ISAAC_SOURCE_ROOT',
    '-DISAAC_SOURCE_ROOT=',
    'ISAAC_CARB_LIBRARY',
    '-DISAAC_CARB_LIBRARY=',
    'ISAAC_CARB_INCLUDE_OVERRIDE',
    '-DISAAC_CARB_INCLUDE_OVERRIDE=',
    'ISAAC_USD_RUNTIME_DIR',
    '-DISAAC_USD_RUNTIME_DIR=',
    'ISAAC="$(cd "$ISAAC" && pwd -P)"',
    'USD_DEV="$(cd "$USD_DEV" && pwd -P)"',
    'rm -f "$PLUGIN"',
    'readelf -h "$PLUGIN"',
):
    assert token in text, token
cmake=(root/"extensions/isaac.radeon.primdata.cpu/CMakeLists.txt").read_text()
assert 'IPrimDataReaderManager.h missing beside IPrimDataReader.h' in cmake
assert 'ISAAC_CARB_LIBRARY' in cmake and '${ISAAC_CARB_LIBRARY}' in cmake
assert 'readelf -Ws "$PLUGIN" | grep -q' not in text
assert 'readelf -d "$PLUGIN" | grep -q' not in text
assert 'provider-readelf-ws.txt' in text
assert 'provider-readelf-d.txt' in text
PY_PROVIDER_BUILD_HELPER


echo "=== provider build-helper execution regression ==="
FAKE_BUILD_BIN="$TMP/provider-build-bin"
FAKE_BUILD_ISAAC="$TMP/provider build isaac"
FAKE_BUILD_USD="$TMP/provider build usd"
FAKE_BUILD_SOURCE="$TMP/provider source"
FAKE_BUILD_CARB="$TMP/provider carb"
FAKE_BUILD_CARB_LIB="$TMP/provider carb lib/libcarb.so"
FAKE_BUILD_RUNTIME="$TMP/provider usd runtime"
FAKE_BUILD_PHYSX="$TMP/provider physx"
FAKE_CMAKE_LOG="$TMP/provider-cmake-args.txt"
FAKE_CMAKE_SOURCE="$TMP/provider-cmake-source.txt"
PROVIDER_TRACKED_DIFF_BEFORE="$TMP/provider-tracked-before.diff"
PROVIDER_TRACKED_DIFF_AFTER="$TMP/provider-tracked-after.diff"
mkdir -p \
  "$FAKE_BUILD_BIN" \
  "$FAKE_BUILD_ISAAC" \
  "$FAKE_BUILD_USD/include/pxr" \
  "$FAKE_BUILD_SOURCE" \
  "$FAKE_BUILD_CARB/carb" \
  "$(dirname "$FAKE_BUILD_CARB_LIB")" \
  "$FAKE_BUILD_RUNTIME" \
  "$FAKE_BUILD_PHYSX/omni/ovruntime/include/omni/physx" \
  "$FAKE_BUILD_PHYSX/omni/ovruntime/include/omni/physics/tensors"
: > "$FAKE_BUILD_CARB_LIB"
: > "$FAKE_BUILD_RUNTIME/libusd_tf.so"
cat > "$FAKE_BUILD_PHYSX/omni/ovruntime/include/omni/physx/IPhysxSimulation.h" <<'FAKE_PHYSX_SIM'
CARB_PLUGIN_INTERFACE("omni::physx::IPhysxSimulation", 5, 0)
FAKE_PHYSX_SIM
: > "$FAKE_BUILD_PHYSX/omni/ovruntime/include/omni/physx/ContactEvent.h"
: > "$FAKE_BUILD_PHYSX/omni/ovruntime/include/omni/physics/tensors/IArticulationView.h"
cat > "$FAKE_BUILD_PHYSX/omni/ovruntime/include/omni/physics/tensors/TensorApi.h" <<'FAKE_TENSOR_API'
CARB_PLUGIN_INTERFACE("omni::physics::tensors::TensorApi", 0, 1)
FAKE_TENSOR_API
cat > "$FAKE_BUILD_BIN/cmake" <<'FAKE_PROVIDER_CMAKE'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--build" ]]; then
  source_root="$(cat "$FAKE_CMAKE_SOURCE")"
  output="$source_root/bin/libisaac.radeon.primdata.cpu.plugin.so"
  mkdir -p "$(dirname "$output")"
  printf 'fake-provider-binary\n' > "$output"
  exit 0
fi
# build-cpu-provider.sh must remove a stale output before configure.
[[ ! -e "$FAKE_PROVIDER_PLUGIN" ]] || {
  echo "stale provider plugin survived into configure" >&2
  exit 99
}
printf '%s\n' "$@" > "$FAKE_CMAKE_LOG"
while (( $# > 0 )); do
  if [[ "$1" == "-S" ]]; then
    shift
    printf '%s\n' "$1" > "$FAKE_CMAKE_SOURCE"
  elif [[ "$1" == "-B" ]]; then
    shift
    mkdir -p "$1"
  fi
  shift
done
FAKE_PROVIDER_CMAKE
cat > "$FAKE_BUILD_BIN/readelf" <<'FAKE_PROVIDER_READELF'
#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  -h) exit 0 ;;
  -d) printf ' 0x0000000000000001 (NEEDED) Shared library: [libusd_tf.so]\n'; exit 0 ;;
  -Ws) printf '    42: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND isaacRadeonAuditJointState\n'; exit 0 ;;
  *) exit 0 ;;
esac
FAKE_PROVIDER_READELF
chmod +x "$FAKE_BUILD_BIN/cmake" "$FAKE_BUILD_BIN/readelf"
mkdir -p "$(dirname "$PROVIDER_DUMMY")"
printf 'stale\n' > "$PROVIDER_DUMMY"
PROVIDER_DUMMY_CREATED=1
git -C "$ROOT" diff --binary -- \
  extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp \
  extensions/isaac.radeon.primdata.cpu/CMakeLists.txt > "$PROVIDER_TRACKED_DIFF_BEFORE"
PATH="$FAKE_BUILD_BIN:$PATH" \
FAKE_PROVIDER_PLUGIN="$PROVIDER_DUMMY" \
FAKE_CMAKE_LOG="$FAKE_CMAKE_LOG" \
FAKE_CMAKE_SOURCE="$FAKE_CMAKE_SOURCE" \
ISAAC_SOURCE_ROOT="$FAKE_BUILD_SOURCE" \
ISAAC_CARB_LIBRARY="$FAKE_BUILD_CARB_LIB" \
ISAAC_CARB_INCLUDE_OVERRIDE="$FAKE_BUILD_CARB" \
ISAAC_USD_RUNTIME_DIR="$FAKE_BUILD_RUNTIME" \
PHYSX_SDK_ROOT="$FAKE_BUILD_PHYSX" \
  "$ROOT/scripts/build-cpu-provider.sh" "$FAKE_BUILD_ISAAC" "$FAKE_BUILD_USD" \
  > "$TMP/provider-build-helper.out"
grep -Fq -- "-DISAAC_SOURCE_ROOT=$FAKE_BUILD_SOURCE" "$FAKE_CMAKE_LOG"
grep -Fq -- "-DISAAC_CARB_LIBRARY=$FAKE_BUILD_CARB_LIB" "$FAKE_CMAKE_LOG"
grep -Fq -- "-DISAAC_CARB_INCLUDE_OVERRIDE=$FAKE_BUILD_CARB" "$FAKE_CMAKE_LOG"
grep -Fq -- "-DISAAC_USD_RUNTIME_DIR=$FAKE_BUILD_RUNTIME" "$FAKE_CMAKE_LOG"
grep -Fq 'CPU_PROVIDER_CUDA_HARDLINK=NO' "$TMP/provider-build-helper.out"
grep -Fq '/isaac-radeon-provider.' "$FAKE_CMAKE_SOURCE"
grep -Eq 'P7_CONTACT_PROVIDER_PATCH=(APPLIED|ALREADY_PRESENT)' "$TMP/provider-build-helper.out"
grep -Eq 'P8_ARTICULATION_PROVIDER_PATCH=(APPLIED_AFTER_P7|ALREADY_PRESENT)' "$TMP/provider-build-helper.out"
git -C "$ROOT" diff --binary -- \
  extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp \
  extensions/isaac.radeon.primdata.cpu/CMakeLists.txt > "$PROVIDER_TRACKED_DIFF_AFTER"
cmp -s "$PROVIDER_TRACKED_DIFF_BEFORE" "$PROVIDER_TRACKED_DIFF_AFTER" || {
  echo 'provider build mutated tracked provider source' >&2
  exit 99
}
rm -f "$PROVIDER_DUMMY"
PROVIDER_DUMMY_CREATED=0

echo "=== CPU provider C++ contract compile ==="
CXX_BIN="${CXX:-c++}"
command -v "$CXX_BIN" >/dev/null 2>&1
audit_run 60 "$CXX_BIN" -std=c++17 -fsyntax-only \
  -Wall -Wextra -Wpedantic -Werror \
  -Wno-unused-const-variable \
  -I"$ROOT/tests/fake_provider_sdk" \
  "$ROOT/extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp"



echo "=== CPU provider native contract runtime ==="
audit_run 60 "$CXX_BIN" -std=c++17 \
  -Wall -Wextra -Wpedantic -Werror \
  -Wno-unused-const-variable \
  -I"$ROOT/tests/fake_provider_sdk" \
  "$ROOT/tests/provider_cpu_contract.cpp" \
  -o "$TMP/provider-cpu-contract"
audit_run 30 "$TMP/provider-cpu-contract"

echo "=== official Raycast CPU-provider probe guard ==="
python3 - "$ROOT" <<'PY_PROVIDER_RAYCAST'
import sys
from pathlib import Path
root=Path(sys.argv[1])
s=(root/'scripts/probe-cpu-provider-raycast.py').read_text()
for token in (
    'IsaacRaycastSensor.Define',
    'CreateRayDirectionsAttr',
    'CreateRayTimeOffsetsAttr(Vt.FloatArray([]))',
    'acquire_raycast_sensor_interface',
    'iface.create_sensor',
    'iface.get_sensor_reading',
    'created, err = await ctx.new_stage_async()',
    'if not created:',
    'UsdGeom.SetStageMetersPerUnit(stage, 1.0)',
    'abs(depth - 4.0) <= 0.25',
    'official_raycast_ready',
):
    assert token in s, token
lowlevel=(root/'scripts/probe-lowlevel-physx.py').read_text()
assert 'UsdGeom.SetStageMetersPerUnit(stage, 1.0)' in lowlevel
PY_PROVIDER_RAYCAST


echo "=== runtime extension version audit guard ==="
grep -q 'direct_lock_verified' "$ROOT/scripts/audit-runtime-extension-versions.py"
grep -q 'exact_lock_mismatches' "$ROOT/scripts/audit-runtime-extension-versions.py"

echo "=== app direct dependency version locks ==="
python3 - "$ROOT" <<'PY_APP_LOCKS'
import sys, tomllib
from pathlib import Path
root = Path(sys.argv[1])
expected = {
    "omni.kit.loop-isaac": "=1.6.2",
    "omni.kit.compatibility_mode": "=1.5.3",
    "omni.hydra.pxr": "=1.2.7",
    "omni.usd": "=1.19.11",
    "omni.kit.mainwindow": "=1.0.4",
    "omni.kit.viewport.utility": "=2.1.2",
    "omni.kit.viewport.pxr": "=107.0.0",
    "omni.kit.viewport.window": "=110.0.5",
    "omni.kit.window.stage": "=2.6.4",
    "omni.kit.window.property": "=1.15.2",
    "omni.kit.window.toolbar": "=3.0.3",
    "omni.kit.window.status_bar": "=0.1.11",
    "omni.kit.window.content_browser": "=3.1.14",
    "omni.kit.window.console": "=1.1.12",
    "omni.kit.window.extensions": "=1.7.0",
    "omni.physx": "=110.4.4",
    "omni.physics.tensors": "=110.4.4",
    "omni.timeline": "=1.1.2",
    "isaacsim.robot.schema": "=7.0.2",
    "isaacsim.core.simulation_manager": "=1.17.4",
    "isaacsim.core.experimental.prims": "=1.8.9",
    "isaacsim.app.setup": "=1.12.0",
    "isaacsim.asset.importer.urdf": "=3.11.12",
    "isaacsim.asset.importer.urdf.ui": "=1.4.6",
    "omni.physx.tensors": "=110.4.4",
    "usdrt.scenegraph": "=7.6.3",
    "omni.kit.pip_archive": "=0.0.0",
}
for app in sorted((root / "apps").glob("*.kit")):
    data = tomllib.loads(app.read_text())
    for name, spec in (data.get("dependencies") or {}).items():
        assert isinstance(spec, dict), (app.name, name, spec)
        assert spec.get("version") == expected[name], (app.name, name, spec, expected.get(name))
PY_APP_LOCKS

echo "=== minimal app forbidden-dependency policy ==="
python3 - "$ROOT" <<'PY_MINIMAL_APP_POLICY'
import sys, tomllib
from pathlib import Path
root = Path(sys.argv[1])

def deps(name):
    data = tomllib.loads((root / "apps" / name).read_text())
    return set(data.get("dependencies", {}))

nvidia_prefixes = (
    "omni.hydra.rtx", "omni.rtx", "omni.sensors.nv", "omni.replicator.nv",
    "isaacsim.sensors.rtx", "isaacsim.sensors.experimental.rtx",
    "isaacsim.robot_motion.cumotion",
)
for app in sorted((root / "apps").glob("*.kit")):
    direct = deps(app.name)
    bad = sorted(d for d in direct if d.startswith(nvidia_prefixes))
    assert not bad, (app.name, bad)

storm_core = deps("isaac.radeon.storm.core.kit")
assert storm_core == {"omni.kit.loop-isaac", "omni.hydra.pxr", "omni.kit.compatibility_mode", "omni.usd"}, storm_core
assert "omni.kit.viewport.window" not in storm_core
assert "omni.kit.viewport.pxr" not in storm_core

storm_window = deps("isaac.radeon.storm.window.kit")
assert "omni.kit.viewport.pxr" in storm_window
assert "omni.hydra.pxr" in storm_window
assert "omni.hydra.rtx" not in storm_window
assert "omni.kit.viewport.rtx" not in storm_window

physx = deps("isaac.radeon.physx.minimal.kit")
assert physx == {"omni.kit.loop-isaac", "omni.physx", "omni.usd"}, physx

raycast = deps("isaac.radeon.cpu.provider.raycast.kit")
for forbidden in (
    "isaacsim.core.experimental.prims",
    "isaacsim.core.experimental.primdata",
    "isaacsim.sensors.experimental.physics",
):
    assert forbidden not in raycast, (forbidden, raycast)
PY_MINIMAL_APP_POLICY

echo "=== provider app ordering guard ==="
python3 - "$ROOT" <<'PY_PROVIDER_APPS'
import sys, tomllib
from pathlib import Path
root = Path(sys.argv[1])
for name in (
    "isaac.radeon.cpu.provider.import.kit",
    "isaac.radeon.cpu.provider.raycast.kit",
):
    data = tomllib.loads((root / "apps" / name).read_text())
    deps = set(data.get("dependencies", {}))
    forbidden = {
        "isaacsim.core.experimental.prims",
        "isaacsim.core.experimental.primdata",
        "isaacsim.sensors.experimental.physics",
    }
    assert not (deps & forbidden), (name, deps & forbidden)
raycast = tomllib.loads((root / "apps/isaac.radeon.cpu.provider.raycast.kit").read_text())
raycast_deps = set(raycast.get("dependencies", {}))
for required in ("omni.physx", "omni.timeline", "omni.usd", "isaacsim.robot.schema"):
    assert required in raycast_deps, required
PY_PROVIDER_APPS

echo "=== CPU primdata provider contract guard ==="
python3 - "$ROOT" <<'PY_CPU_PROVIDER'
import sys, tomllib
from pathlib import Path
root = Path(sys.argv[1])
ext = root / "extensions/isaac.radeon.primdata.cpu"
cfg = tomllib.loads((ext / "config/extension.toml").read_text())
src = (ext / "src/cpuPrimDataProvider.cpp").read_text()
cmake = (ext / "CMakeLists.txt").read_text()
probe = (root / "scripts/probe-cpu-provider-import.py").read_text()
assert cfg["package"]["version"] == "0.0.1"
assert "IPrimDataReader" in src and "IPrimDataReaderManager" in src
assert "createRigidBodyView" in src and "getPrimWorldTransform" in src
assert "createArticulationView" in src and "return nullptr" in src
assert "getDeviceOrdinal() const override { return -1; }" in src
assert "return it->second.size();" in src
assert "sizeof(float)" not in src[src.find("size_t getBufferSize"):src.find("int getBufferDevice")]
assert "enableContactReporting" in src and "return false" in src
assert "libcuda" not in src and "cudaMalloc" not in src and "cudaMemcpy" not in src
assert "isaacsim/core/experimental/prims/IPrimDataReader.h" in cmake
assert "prim_data_reader_provider_extension" in probe
assert "set_extension_enabled_immediate(PROVIDER, True)" in probe
assert "set_extension_enabled_immediate(PRIMS, True)" in probe
PY_CPU_PROVIDER

echo "=== native sensor exact-version selection guard ==="
python3 - "$ROOT" <<'PY_NATIVE_SENSOR_VERSION'
import sys
from pathlib import Path
root = Path(sys.argv[1])
probe = (root / "scripts/probe-native-sensor-binding.py").read_text()
runner = (root / "scripts/run-native-sensor-binding.sh").read_text()
assert 'EXPECTED_VERSION = "4.0.0"' in probe
assert 'ISAAC_RADEON_ISAAC_ROOT' in probe
assert 'Never choose by lexical path order.' in probe
assert 'ambiguous native sensor extension candidates' in probe
assert 'export ISAAC_RADEON_ISAAC_ROOT="$ISAAC"' in runner
PY_NATIVE_SENSOR_VERSION

echo "=== native sensor bypass guard ==="
python3 - "$ROOT" <<'PY_NATIVE_SENSOR'
import sys
from pathlib import Path
root = Path(sys.argv[1])
probe = (root / "scripts/probe-native-sensor-binding.py").read_text()
audit = (root / "scripts/audit-native-sensor-backend.py").read_text()
app = (root / "apps/isaac.radeon.sensor.native.minimal.kit").read_text()
assert "importlib.util.spec_from_file_location" in probe
assert "framework.load_plugins" in probe
assert "isaacsim.sensors.experimental.physics" not in [
    line.strip().strip('"').split('"')[0]
    for line in app.splitlines()
    if line.strip().startswith('"isaacsim.sensors.experimental.physics"')
]
for symbol in (
    "acquire_imu_sensor_interface",
    "acquire_contact_sensor_interface",
    "acquire_effort_sensor_interface",
    "acquire_joint_state_sensor_interface",
    "acquire_raycast_sensor_interface",
):
    assert symbol in probe
assert "cuda_nvidia_needed" in audit and "native_backend_looks_cuda_free" in audit
PY_NATIVE_SENSOR

echo "=== sensory_lite unit tests ==="
if [[ "${ISAAC_RADEON_SKIP_UNIT_TESTS:-0}" == "1" ]]; then
  echo "SKIP: unit tests requested separately via ISAAC_RADEON_SKIP_UNIT_TESTS=1"
else
  PYTHONPATH="$ROOT" audit_run 120 python3 -m unittest discover -s "$ROOT/tests" -q
fi

echo "=== native SONAME resolution regression ==="
if command -v cc >/dev/null 2>&1 && command -v readelf >/dev/null 2>&1; then
  ELF_ROOT="$TMP/elf isaac"
  ELF_DIR="$ELF_ROOT/exts/fake/bin"
  mkdir -p "$ELF_DIR"
  cat > "$TMP/dep.c" <<'ELF_DEP'
int dep(void) { return 7; }
ELF_DEP
  cc -shared -fPIC "$TMP/dep.c" -Wl,-soname,libbundleddep.so.1 \
    -o "$ELF_DIR/libbundleddep.so.1.2"
  ln -s libbundleddep.so.1.2 "$ELF_DIR/libbundleddep.so.1"
  ln -s libbundleddep.so.1.2 "$ELF_DIR/libbundleddep.so"

  cat > "$TMP/missing.c" <<'ELF_MISSING'
int missing(void) { return 9; }
ELF_MISSING
  cc -shared -fPIC "$TMP/missing.c" -Wl,-soname,libisaacradeonmissing.so.9 \
    -o "$TMP/libisaacradeonmissing.so.9"
  ln -s libisaacradeonmissing.so.9 "$TMP/libisaacradeonmissing.so"

  cat > "$TMP/plugin.c" <<'ELF_PLUGIN'
extern int dep(void); extern int missing(void);
int plugin(void) { return dep() + missing(); }
ELF_PLUGIN
  cc -shared -fPIC "$TMP/plugin.c" \
    -L"$ELF_DIR" -L"$TMP" -lbundleddep -lisaacradeonmissing \
    -o "$ELF_DIR/libplugin.so"
  rm -f "$TMP/libisaacradeonmissing.so" "$TMP/libisaacradeonmissing.so.9"

  audit_run 60 python3 "$ROOT/scripts/audit-native-deps.py" "$ELF_ROOT" > "$TMP/elf-audit.json"
  python3 - "$TMP/elf-audit.json" <<'PY_ELF_ASSERT'
import json, sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
missing=set(d["strong_unresolved_sonames"])
assert "libisaacradeonmissing.so.9" in missing, missing
assert "libbundleddep.so.1" not in missing, missing
PY_ELF_ASSERT
else
  echo "SKIP: cc/readelf not installed"
fi

echo "=== packman XML escaping regression ==="
cat > "$TMP/in.xml" <<'XML_TEST'
<project><dependency name="usd-release"><package name="usd&amp;special" version="0.25.11&amp;test"/></dependency></project>
XML_TEST
audit_run 30 python3 "$ROOT/scripts/make-usd-packman-project.py" "$TMP/in.xml" "$TMP/out.xml" >/dev/null
audit_run 30 python3 - "$TMP/out.xml" <<'PY_XML'
import sys, xml.etree.ElementTree as ET
root = ET.parse(sys.argv[1]).getroot()
pkg = root.find("./dependency/package")
assert pkg is not None
assert pkg.get("name") == "usd&special"
assert pkg.get("version") == "0.25.11&test"
PY_XML

echo "=== CMake configure smoke ==="
if command -v cmake >/dev/null 2>&1; then
  FAKE_ISAAC="$TMP/fake isaac cmake"
  FAKE_USD="$TMP/fake usd cmake"
  FAKE_PHYSX="$TMP/fake physx cmake"
  mkdir -p \
    "$FAKE_ISAAC/kit/python/include/python3.12" \
    "$FAKE_ISAAC/kit/python/lib" \
    "$FAKE_ISAAC/kit/dev/fabric/include/omni/fabric/core" \
    "$FAKE_ISAAC/kit/dev/fabric/include/omni/fabric/stage/interface" \
    "$FAKE_ISAAC/extscache/omni.usd.libs-test/bin" \
    "$FAKE_USD/include" \
    "$FAKE_PHYSX/omni/ovruntime/include/omni/physx"
  : > "$FAKE_ISAAC/kit/python/include/python3.12/Python.h"
  : > "$FAKE_ISAAC/kit/python/lib/libpython3.12.so"
  : > "$FAKE_ISAAC/kit/libcarb.so"
  : > "$FAKE_ISAAC/kit/dev/fabric/include/omni/fabric/RationalTime.h"
  : > "$FAKE_ISAAC/kit/dev/fabric/include/omni/fabric/FabricTime.h"
  : > "$FAKE_ISAAC/kit/dev/fabric/include/omni/fabric/core/RationalTime.h"
  : > "$FAKE_ISAAC/kit/dev/fabric/include/omni/fabric/stage/interface/IStageReaderWriter.h"
  : > "$FAKE_PHYSX/omni/ovruntime/include/omni/physx/IPhysxSimulation.h"
  : > "$FAKE_PHYSX/omni/ovruntime/include/omni/physx/ContactEvent.h"
  : > "$FAKE_PHYSX/omni/ovruntime/include/omni/physx/EventSubscriptionRegistry.h"
  : > "$FAKE_PHYSX/omni/ovruntime/include/omni/physx/TriggerEvent.h"
  for n in tf sdf vt hd hf plug usd usdGeom usdUtils gf; do
    : > "$FAKE_ISAAC/extscache/omni.usd.libs-test/bin/libusd_${n}.so"
  done
  mkdir -p \
    "$FAKE_ISAAC/exts/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims" \
    "$FAKE_ISAAC/exts/isaacsim.core.simulation_manager/include/isaacsim/core/simulation_manager" \
    "$FAKE_ISAAC/exts/isaacsim.sensors.experimental.physics/include/isaacsim/sensors/experimental/physics" \
    "$FAKE_ISAAC/kit/include/carb"
  cp "$ROOT/tests/fake_provider_sdk/isaacsim/core/experimental/prims/IPrimDataReader.h" \
    "$FAKE_ISAAC/exts/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims/IPrimDataReader.h"
  cp "$ROOT/tests/fake_provider_sdk/isaacsim/core/experimental/prims/IPrimDataReaderManager.h" \
    "$FAKE_ISAAC/exts/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims/IPrimDataReaderManager.h"
  cp "$ROOT/tests/fake_provider_sdk/isaacsim/core/experimental/prims/SdfPathToken.h" \
    "$FAKE_ISAAC/exts/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims/SdfPathToken.h"
  cp "$ROOT/tests/fake_provider_sdk/isaacsim/core/simulation_manager/ISimulationManager.h" \
    "$FAKE_ISAAC/exts/isaacsim.core.simulation_manager/include/isaacsim/core/simulation_manager/ISimulationManager.h"
  cp "$ROOT/tests/fake_provider_sdk/isaacsim/sensors/experimental/physics/IJointStateSensor.h" \
    "$FAKE_ISAAC/exts/isaacsim.sensors.experimental.physics/include/isaacsim/sensors/experimental/physics/IJointStateSensor.h"
  cp "$ROOT/tests/fake_provider_sdk/carb/PluginUtils.h" \
    "$FAKE_ISAAC/kit/include/carb/PluginUtils.h"
  audit_run 30 cmake -S "$ROOT/experiments/usd-abi-smoke" -B "$TMP/cmake-abi" \
    -DISAAC_ROOT="$FAKE_ISAAC" -DUSD_DEV_ROOT="$FAKE_USD" >/dev/null
  audit_run 30 cmake -S "$ROOT/experiments/null-hydra-delegate" -B "$TMP/cmake-null" \
    -DISAAC_ROOT="$FAKE_ISAAC" -DUSD_DEV_ROOT="$FAKE_USD" >/dev/null
  audit_run 30 cmake -S "$ROOT/extensions/isaac.radeon.primdata.cpu" -B "$TMP/cmake-cpu-provider" \
    -DISAAC_ROOT="$FAKE_ISAAC" -DUSD_DEV_ROOT="$FAKE_USD" -DPHYSX_SDK_ROOT="$FAKE_PHYSX" >/dev/null
else
  echo "SKIP: cmake not installed"
fi

echo "STATIC_AUDIT=PASS"
