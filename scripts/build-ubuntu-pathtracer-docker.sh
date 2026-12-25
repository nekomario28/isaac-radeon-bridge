#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Build a portable Ubuntu 24.04 (glibc 2.39) HdRadeonPathTracer plugin bundle
# (libhdRadeonPathTracer.so + plugInfo.json + SPIR-V shaders, zero host RPATH)
# inside an Ubuntu 24.04 Docker image so Ubuntu prebuilt releases include the
# full Path Tracer plugin out of the box.
#
# Usage:
#   ./scripts/build-ubuntu-pathtracer-docker.sh [--image <tag>] [--isaac-root <dir>] [--out-dir <dir>]

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"

IMAGE=""
if command -v docker >/dev/null 2>&1; then
  IMAGE="$(docker images --format '{{.Repository}}:{{.Tag}}' 'ghcr.io/nekomario28/isaac-radeon-bridge' 2>/dev/null | head -n1 || true)"
fi
IMAGE="${IMAGE:-ghcr.io/nekomario28/isaac-radeon-bridge:v0.7.3}"
ISAAC_ROOT_ARG=""
OUT_DIR="$ROOT/build/hd-radeon-pathtracer-ubuntu24.04/plugin"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image)
      shift
      IMAGE="${1:?--image requires a tag}"
      ;;
    --isaac-root)
      shift
      ISAAC_ROOT_ARG="${1:?--isaac-root requires a path}"
      ;;
    --out-dir)
      shift
      OUT_DIR="${1:?--out-dir requires a path}"
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

ISAAC_ROOT="${ISAAC_ROOT_ARG:-$(isaac_radeon_detect_isaac_root)}"
USD_DEV_REAL="$(readlink -f "$ROOT/_deps/usd-release")"
[[ -d "$USD_DEV_REAL/include/pxr" ]] || {
  echo "OpenUSD dev headers missing at $ROOT/_deps/usd-release; run ./scripts/bootstrap-usd-dev.sh $ISAAC_ROOT" >&2
  exit 2
}
USD_LIB_DIR="$(dirname "$(find "$ISAAC_ROOT/extscache" -maxdepth 3 -name 'libusd_hd.so' 2>/dev/null | head -n1)")"
PY_INC_DIR="$ISAAC_ROOT/kit/python/include/python3.12"
PY_LIB_DIR="$ISAAC_ROOT/kit/python/lib"
[[ -d "$USD_LIB_DIR" && -d "$PY_INC_DIR" && -d "$PY_LIB_DIR" ]] || {
  echo "Isaac Sim OpenUSD / Python 3.12 dev libraries not found under $ISAAC_ROOT" >&2
  exit 2
}

mkdir -p "$OUT_DIR"
OUT_REAL="$(cd "$OUT_DIR" && pwd)"
VULKAN_INC="$(readlink -f "$ROOT/_deps/Vulkan-Headers/include")"

docker run --rm \
  -u "$(id -u):$(id -g)" \
  -v "$ROOT/plugins/hdRadeonPathTracer:/src/plugin:ro" \
  -v "$ROOT/compat:/src/compat:ro" \
  -v "$ROOT/shaders:/src/shaders:ro" \
  -v "$USD_DEV_REAL/include:/deps/usd-include:ro" \
  -v "$USD_LIB_DIR:/deps/usd-lib:ro" \
  -v "$PY_INC_DIR:/deps/py-include:ro" \
  -v "$PY_LIB_DIR:/deps/py-lib:ro" \
  -v "$VULKAN_INC:/deps/vk-include:ro" \
  -v "$OUT_REAL:/out:rw" \
  "$IMAGE" bash -euo pipefail -c '
    for _shader in /src/shaders/radeon-pathtracer*.comp; do
      _base="$(basename "$_shader")"
      glslangValidator -V --target-env vulkan1.2 -I/src/shaders "$_shader" -o "/out/${_base}.spv"
    done
    cp -f /src/plugin/plugInfo.json /out/plugInfo.json
    shopt -s nullglob
    PT_ENGINE_SRCS=(/src/plugin/pt_*.cpp)
    PT_HYDRA_SRCS=(/src/plugin/hydra_*.cpp)
    shopt -u nullglob
    g++ -std=c++20 -O3 -DNDEBUG -fPIC -shared \
      -Wall -Wextra -Wno-missing-field-initializers \
      -DMFB_PACKAGE_NAME=hdRadeonPathTracer \
      -DMFB_ALT_PACKAGE_NAME=hdRadeonPathTracer \
      -DMFB_PACKAGE_MODULE=HdRadeonPathTracer \
      -I/src/plugin \
      -I/src/compat \
      -isystem /deps/vk-include \
      -isystem /deps/usd-include \
      -isystem /deps/py-include \
      /src/plugin/hdRadeonPathTracer.cpp "${PT_HYDRA_SRCS[@]}" "${PT_ENGINE_SRCS[@]}" \
      -L/deps/usd-lib -L/deps/py-lib \
      -Wl,--no-as-needed \
      -lusd_ar -lusd_hd -lusd_hf -lusd_hgi -lusd_hio -lusd_tf -lusd_sdf -lusd_sdr -lusd_usd -lusd_usdShade -lusd_usdUtils -lusd_plug -lusd_vt -lusd_gf -lusd_python -lusd_boost -lpython3.12 \
      -Wl,--as-needed \
      -Wl,-l:libvulkan.so.1 -ldl -lpthread -Wl,-z,defs \
      -o /out/libhdRadeonPathTracer.so
    g++ -std=c++20 -O3 -DNDEBUG -fPIC -shared \
      -Wall -Wextra -Wno-missing-field-initializers \
      -I/src/plugin \
      -I/src/compat \
      -isystem /deps/vk-include \
      /src/plugin/radeon_pathtracer_capi.cpp "${PT_ENGINE_SRCS[@]}" \
      -Wl,-l:libvulkan.so.1 -ldl -lpthread -Wl,-z,defs \
      -o /out/libradeon_pathtracer_engine.so
  '

echo "UBUNTU_PATHTRACER_BUILT=$OUT_REAL"
readelf -d "$OUT_REAL/libhdRadeonPathTracer.so" "$OUT_REAL/libradeon_pathtracer_engine.so" | grep -E "File:|NEEDED|RPATH|RUNPATH"
