#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_acquire_heavy_lock glslang-build

DEST="${1:-$ROOT/_deps/glslang}"
BUILD="${2:-$ROOT/build/glslang}"
REPO_URL="https://github.com/KhronosGroup/glslang.git"
PINNED_SHA="3c14556a7001b5138205b7028d848d890e75a3e4"
WORK_BUILD="${ISAAC_RADEON_GLSLANG_WORK_BUILD:-/tmp/isaac-radeon-glslang-${UID}-${PINNED_SHA}}"
CACHE_MARKER="$WORK_BUILD/.isaac-radeon-glslang-sha"

command -v git >/dev/null 2>&1 || { echo "GLSLANG_BOOTSTRAP_ERROR=git_not_found" >&2; exit 20; }
command -v cmake >/dev/null 2>&1 || { echo "GLSLANG_BOOTSTRAP_ERROR=cmake_not_found" >&2; exit 21; }
command -v python3 >/dev/null 2>&1 || { echo "GLSLANG_BOOTSTRAP_ERROR=python3_not_found" >&2; exit 22; }

mkdir -p "$(dirname "$DEST")" "$(dirname "$BUILD")"
if [[ -d "$DEST/.git" ]]; then
  origin="$(git -C "$DEST" remote get-url origin 2>/dev/null || true)"
  if [[ "$origin" != "$REPO_URL" && "$origin" != "https://github.com/KhronosGroup/glslang" ]]; then
    rm -rf "$DEST"
  fi
elif [[ -e "$DEST" ]]; then
  rm -rf "$DEST"
fi

if [[ ! -d "$DEST/.git" ]]; then
  git init -q "$DEST"
  git -C "$DEST" remote add origin "$REPO_URL"
fi

git -C "$DEST" fetch --no-tags --depth=1 origin "$PINNED_SHA"
git -C "$DEST" checkout -q --detach --force FETCH_HEAD
git -C "$DEST" reset -q --hard "$PINNED_SHA"
git -C "$DEST" clean -q -ffdx

actual_sha="$(git -C "$DEST" rev-parse HEAD)"
[[ "$actual_sha" == "$PINNED_SHA" ]] || {
  echo "GLSLANG_SHA_MISMATCH expected=$PINNED_SHA actual=$actual_sha" >&2
  exit 23
}
[[ -z "$(git -C "$DEST" status --porcelain --untracked-files=all)" ]] || {
  echo "GLSLANG_WORKTREE_DIRTY" >&2
  exit 24
}

WORK_BIN="$WORK_BUILD/StandAlone/glslang"
cache_ok=0
if [[ -x "$WORK_BIN" && -f "$CACHE_MARKER" ]] \
    && [[ "$(cat "$CACHE_MARKER" 2>/dev/null || true)" == "$PINNED_SHA" ]]; then
  cache_ok=1
fi

if (( cache_ok == 0 )); then
  rm -rf "$WORK_BUILD"
  cmake -S "$DEST" -B "$WORK_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGLSLANG_TESTS=OFF \
    -DGLSLANG_ENABLE_INSTALL=OFF \
    -DENABLE_OPT=OFF \
    -DENABLE_HLSL=OFF \
    -DENABLE_GLSLANG_BINARIES=ON \
    -DENABLE_PCH=OFF
  cmake --build "$WORK_BUILD" --target glslang-standalone --parallel "${GLSLANG_BUILD_JOBS:-4}"
  [[ -x "$WORK_BIN" ]] || { echo "GLSLANG_BOOTSTRAP_ERROR=work_binary_missing path=$WORK_BIN" >&2; exit 25; }
  printf '%s\n' "$PINNED_SHA" > "$CACHE_MARKER"
  echo "GLSLANG_TMPFS_CACHE=MISS"
else
  echo "GLSLANG_TMPFS_CACHE=HIT"
fi

# Consumers historically expect build/glslang/StandAlone/glslang. Keep that
# contract while the expensive compile tree stays on /tmp instead of root.
rm -rf "$BUILD"
mkdir -p "$BUILD/StandAlone"
cp "$WORK_BIN" "$BUILD/StandAlone/glslang"
BIN="$BUILD/StandAlone/glslang"
[[ -x "$BIN" ]] || { echo "GLSLANG_BOOTSTRAP_ERROR=binary_missing path=$BIN" >&2; exit 25; }

echo "GLSLANG_REPO=$REPO_URL"
echo "GLSLANG_SHA=$actual_sha"
echo "GLSLANG_WORK_BUILD=$WORK_BUILD"
echo "GLSLANG_PCH=OFF"
echo "GLSLANG_BIN=$BIN"
echo "GLSLANG_BOOTSTRAP=PASS"
