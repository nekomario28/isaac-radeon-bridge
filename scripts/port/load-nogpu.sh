#!/usr/bin/env bash
# Start Isaac Sim through this checkout WITHOUT a GPU and report what loaded.
#
#   scripts/port/load-nogpu.sh <isaac-root> [tag] [-- extra arguments for the script]
#   LOAD_SCRIPT=scripts/port/contact_friction_probe.py scripts/port/load-nogpu.sh <isaac-root> friction
#
# For checking a new Isaac Sim release, or a change to the launch path, on a machine whose GPU is busy
# or absent. It answers "do the app's extensions resolve, does it start, load USD and simulate on CPU
# PhysX". It says nothing about ZLUDA, GPU PhysX or the path tracer.
#
# Vulkan sees only Mesa's CPU driver (lavapipe), OpenGL is software, ZLUDA and the ROCm PyTorch overlay
# stay out of the process, PhysX runs on the CPU. gpu_watch.py records GPU time, GPU memory and opened
# device nodes of the whole process tree; all must stay at zero.
#
# Needs Mesa lavapipe, gcc and nm. Kit data, logs and the extension cache of the run go to
# $PORT_CHECK_DIR (default build/port-check), not to the user's Kit data. A first start downloads the
# registry-provided Storm extensions. LOAD_SCRIPT must accept --out, --physics and --kit-arg.
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
ISAAC_DIR="${1:?usage: load-nogpu.sh <isaac-root> [tag] [-- script arguments]}"; TAG="${2:-python}"
shift; shift 2>/dev/null || true; [ "${1:-}" = "--" ] && shift
[ -f "$ISAAC_DIR/VERSION" ] || { echo "not an Isaac Sim root (no VERSION file): $ISAAC_DIR" >&2; exit 2; }
ISAAC_DIR="$(cd "$ISAAC_DIR" && pwd)"
VERSION="$(cut -d- -f1 "$ISAAC_DIR/VERSION" | cut -d+ -f1)"
WORK="${PORT_CHECK_DIR:-$ROOT/build/port-check}"
OUT="$WORK/load_${VERSION}_${TAG}"; mkdir -p "$OUT"
LVP="${PORT_CHECK_LVP_ICD:-/usr/share/vulkan/icd.d/lvp_icd.json}"
[ -f "$LVP" ] || { echo "Mesa lavapipe ICD not found: $LVP (set PORT_CHECK_LVP_ICD)" >&2; exit 2; }

# Kit's plugins link libcuda.so.1; without one a dozen of them fail to load. This stand-in exports the
# CUDA driver's function names (taken from the ZLUDA library the bridge already has) and answers
# CUDA_ERROR_NO_DEVICE to every call. It touches no device.
STUB="$WORK/nogpu-cuda-stub"
if [ ! -f "$STUB/libcuda.so.1" ]; then
  mkdir -p "$STUB"
  zluda="$(ls "$ROOT"/_deps/zluda-*/zluda/libnvcuda.so 2>/dev/null | head -1)"
  [ -n "$zluda" ] || { echo "no ZLUDA library under _deps to take the CUDA function names from" >&2; exit 2; }
  { echo '#define S(name) int name(void) { return 100; } /* CUDA_ERROR_NO_DEVICE */'
    nm -D --defined-only "$zluda" | awk '$3 ~ /^cu/ { print "S(" $3 ")" }' | sort -u; } > "$STUB/cuda_stub.c"
  gcc -shared -fPIC -O1 -Wl,-soname,libcuda.so.1 -o "$STUB/libcuda.so.1" "$STUB/cuda_stub.c" || exit 2
  ln -sf libcuda.so.1 "$STUB/libcuda.so"; ln -sf libcuda.so.1 "$STUB/libnvcuda.so"
fi

export ISAAC_ROOT="$ISAAC_DIR" ISAAC_PATH="$ISAAC_DIR" ISAAC="$ISAAC_DIR"
export PYTHONDONTWRITEBYTECODE=1
export ISAAC_RADEON_DISABLE_ZLUDA=1                      # ZLUDA stays out of the process
export LD_LIBRARY_PATH="$STUB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_DRIVER_FILES="$LVP" VK_ICD_FILENAMES="$LVP"
unset ISAAC_RADEON_VK_DEVICE
export MESA_VK_DEVICE_SELECT=10005:0                     # lavapipe; an inherited choice stops the bridge forcing a Radeon
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe   # Storm (OpenGL) on the CPU too
export ISAAC_RADEON_DISABLE_ROCM_TORCH=1; unset ISAAC_RADEON_ROCM_TORCH_DIR   # HIP is never loaded
export ISAAC_RADEON_PATHTRACER=0                         # the path tracer needs ray query; Storm for this check

# Kit does not list lavapipe as a GPU, so its "relaunch in compatibility mode?" check would run on a
# null device and crash; the extension has a setting to skip it. Crash dumps stay local.
kit_args=(--kit-arg=--portable-root "--kit-arg=$WORK/kit-data/$VERSION"
          --kit-arg=--/exts/omni.kit.compatibility_mode/ignoreCompatibilityMode=true
          --kit-arg=--/crashreporter/enabled=false)
cd "$OUT" || exit 2
echo "isaac $ISAAC_DIR ($VERSION)  bridge $ROOT" | tee "$OUT/run.txt"
setsid timeout --signal=TERM --kill-after=20 "${LOAD_TIMEOUT:-900}" \
  "$ROOT/python.sh" --storm "${LOAD_SCRIPT:-$HERE/load_app.py}" --out "$OUT/load.json" --physics "${LOAD_PHYSICS:-cpu}" "${kit_args[@]}" "$@" \
  > "$OUT/kit.log" 2>&1 &
pid=$!
python3 -I "$HERE/gpu_watch.py" "$pid" "$OUT/gpu.json" 1 > "$OUT/gpu_watch.txt" 2>&1 &
wait "$pid"; rc=$?
wait
echo "rc=$rc" | tee -a "$OUT/run.txt"
grep -a -E '^\[(load|patch)|LOAD_|FRICTION_|PATCH_CHECK' "$OUT/kit.log" | tail -24 | cut -c1-700
cat "$OUT/gpu_watch.txt"
echo "results: $OUT"
exit $rc
